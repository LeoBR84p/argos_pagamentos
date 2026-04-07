from __future__ import annotations

import hashlib
import importlib
import json
import logging
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dashboard2.component_context import get_component_context_registry
from paths import (
    ANALYZE_DIR,
    BASE_BP_PATH,
    LOG_DIR,
    MODEL_ARTIFACTS_DIR,
    OUTPUT_DIR,
    PANEL_SCORE_PATH,
    PROJ_DIR,
    TESTS_DIR,
)


logger = logging.getLogger("dashboard2")


def ensure_dashboard_db(force_rebuild: bool = False) -> tuple[Path, dict[str, Any]]:
    """Gera e/ou atualiza base analítica DuckDB do dashboard2 de forma idempotente."""
    try:
        duckdb = importlib.import_module("duckdb")
    except ImportError as exc:
        raise RuntimeError("Dependência ausente: instale duckdb para usar o dashboard2.") from exc

    data_dir = PROJ_DIR / "data"
    manifest_dir = data_dir / "manifests"
    db_path = data_dir / "dashboard.duckdb"
    manifest_path = manifest_dir / "data_manifest.json"
    health_report = PROJ_DIR / "static_reports" / "health_check.html"

    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    health_report.parent.mkdir(parents=True, exist_ok=True)

    previous_manifest = _load_manifest(manifest_path)
    current_sources = _collect_sources()
    current_hashes = {key: _sha256(path) for key, path in current_sources.items()}

    changed_files = [key for key, digest in current_hashes.items() if previous_manifest.get("hashes", {}).get(key) != digest]
    must_rebuild = bool(force_rebuild or not db_path.exists())

    conn = duckdb.connect(str(db_path))
    try:
        if must_rebuild:
            _drop_dashboard_tables(conn)

        _upsert_fact_pagamentos(conn)
        _upsert_fact_scores_modelos(conn)
        _upsert_fact_ensemble(conn)
        _upsert_fact_ia(conn)
        _upsert_dim_destino_bp(conn)
        _upsert_dim_grupo_modelo(conn)
        _upsert_ref_component_context(conn)
        _upsert_fact_model_health(conn)
        _upsert_fact_pipeline_log(conn, previous_manifest, current_sources)
        _upsert_fact_drift(conn, previous_manifest, current_sources)
        _upsert_fact_test_coverage(conn)
        _upsert_ref_ruler_scaler(conn)
    finally:
        conn.close()

    offsets = dict(previous_manifest.get("offsets", {}))
    for log_key in ["pipeline_log", "drift_log"]:
        path = current_sources.get(log_key)
        if path and path.exists():
            offsets[log_key] = path.stat().st_size

    manifest = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "db_path": str(db_path),
        "hashes": current_hashes,
        "offsets": offsets,
        "changed_files": changed_files,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_health_report(health_report, db_path, manifest)
    return db_path, manifest


def _load_manifest(path: Path) -> dict[str, Any]:
    """Carrega manifest anterior, se existir."""
    if not path.exists():
        return {"hashes": {}, "offsets": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Falha ao carregar manifest %s: %s", path, exc, exc_info=True)
        return {"hashes": {}, "offsets": {}}


def _collect_sources() -> dict[str, Path]:
    """Mapeia principais arquivos-fonte usados pela base analítica."""
    latest_analise = _latest_file(OUTPUT_DIR.glob("analise_*.parquet"))
    latest_ia_report = _latest_file(ANALYZE_DIR.glob("analyze_ia_report_*.parquet"))
    coverage_index_tests = TESTS_DIR / "coverage_html" / "index.html"
    coverage_index_log = LOG_DIR / "coverage_html" / "index.html"
    coverage_index = coverage_index_log if coverage_index_log.exists() else coverage_index_tests
    return {
        "painel_score": PANEL_SCORE_PATH,
        "base_bp": BASE_BP_PATH,
        "analise": latest_analise,
        "ia_report": latest_ia_report,
        "pipeline_log": LOG_DIR / "pipeline_log.jsonl",
        "drift_log": LOG_DIR / "drift_monitor.jsonl",
        "coverage_index": coverage_index,
    }


def _latest_file(paths: Any) -> Path:
    """Retorna arquivo mais recente de um iterável de paths; fallback inexistente quando vazio."""
    items = [Path(p) for p in paths]
    if not items:
        return Path("__missing__")
    return max(items, key=lambda p: p.stat().st_mtime_ns)


def _sha256(path: Path) -> str:
    """Calcula hash SHA256 de arquivo; retorna vazio para caminho inexistente."""
    if not path.exists() or not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _drop_dashboard_tables(conn: Any) -> None:
    """Remove tabelas canônicas para rebuild completo."""
    tables = [
        "fact_pagamentos",
        "fact_scores_modelos",
        "fact_ensemble",
        "fact_ia",
        "fact_pipeline_log",
        "fact_drift",
        "fact_model_health",
        "fact_test_coverage",
        "dim_destino_bp",
        "dim_grupo_modelo",
        "ref_component_context",
        "ref_ruler_scaler",
    ]
    for table in tables:
        conn.execute(f"DROP TABLE IF EXISTS {table}")


def _upsert_fact_pagamentos(conn: Any) -> None:
    """Cria tabela fato de pagamentos a partir do painel_score."""
    if not PANEL_SCORE_PATH.exists():
        conn.execute("CREATE TABLE IF NOT EXISTS fact_pagamentos AS SELECT * FROM (SELECT 1 AS no_data) WHERE 1=0")
        return
    df = pd.read_parquet(PANEL_SCORE_PATH)
    for col in ["mont_mi", "mont_mi_z"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    conn.register("tmp_fact_pagamentos", df)
    conn.execute("CREATE OR REPLACE TABLE fact_pagamentos AS SELECT * FROM tmp_fact_pagamentos")


def _upsert_fact_scores_modelos(conn: Any) -> None:
    """Cria fato de score por modelo com flag e grau por registro."""
    analise_path = _latest_file(OUTPUT_DIR.glob("analise_*.parquet"))
    if not analise_path.exists():
        conn.execute("CREATE TABLE IF NOT EXISTS fact_scores_modelos AS SELECT * FROM (SELECT 1 AS no_data) WHERE 1=0")
        return

    df = pd.read_parquet(analise_path)
    id_col = "id" if "id" in df.columns else None
    if id_col is None:
        conn.execute("CREATE TABLE IF NOT EXISTS fact_scores_modelos AS SELECT * FROM (SELECT 1 AS no_data) WHERE 1=0")
        return

    dims = [col for col in ["id", "emp", "no_doc", "data_lancto", "destino", "area_depto", "mont_mi", "score_r_pct"] if col in df.columns]
    flag_cols = [col for col in df.columns if col.startswith("atipico_") and not col.startswith("atipico_degree_")]

    rows: list[pd.DataFrame] = []
    for flag_col in flag_cols:
        model_name = flag_col.replace("atipico_", "")
        degree_col = f"atipico_degree_{model_name}"

        local_cols = dims + [flag_col]
        if degree_col in df.columns:
            local_cols.append(degree_col)

        local = df[local_cols].copy()
        local["modelo"] = model_name
        local["flag_atipico"] = pd.to_numeric(local[flag_col], errors="coerce").fillna(0).astype("int8")
        if degree_col in local.columns:
            local["atipico_degree"] = pd.to_numeric(local[degree_col], errors="coerce")
        else:
            local["atipico_degree"] = pd.NA

        keep_cols = dims + ["modelo", "flag_atipico", "atipico_degree"]
        rows.append(local[keep_cols])

    if not rows:
        out = pd.DataFrame(columns=dims + ["modelo", "flag_atipico", "atipico_degree"])
    else:
        out = pd.concat(rows, ignore_index=True)

    conn.register("tmp_fact_scores_modelos", out)
    conn.execute("CREATE OR REPLACE TABLE fact_scores_modelos AS SELECT * FROM tmp_fact_scores_modelos")


def _upsert_fact_ensemble(conn: Any) -> None:
    """Cria fato do ensemble com score de risco e grupos funcionais."""
    analise_path = _latest_file(OUTPUT_DIR.glob("analise_*.parquet"))
    if not analise_path.exists():
        conn.execute("CREATE TABLE IF NOT EXISTS fact_ensemble AS SELECT * FROM (SELECT 1 AS no_data) WHERE 1=0")
        return

    df = pd.read_parquet(analise_path)
    model_group = _group_map()
    flag_cols = [c for c in df.columns if c.startswith("atipico_") and not c.startswith("atipico_degree_")]

    if flag_cols:
        flag_to_group: dict[str, int] = {}
        for col in flag_cols:
            model = col.replace("atipico_", "")
            if model in model_group:
                flag_to_group[col] = int(model_group[model][0])

        if flag_to_group:
            grouped_cols: dict[int, list[pd.Series]] = {}
            for col, gid in flag_to_group.items():
                active = pd.to_numeric(df[col], errors="coerce").fillna(0).eq(1).astype("int8")
                grouped_cols.setdefault(gid, []).append(active)

            group_flags = pd.DataFrame(index=df.index)
            for gid, series_list in grouped_cols.items():
                if len(series_list) == 1:
                    group_flags[gid] = series_list[0]
                else:
                    stack = pd.concat(series_list, axis=1)
                    group_flags[gid] = stack.max(axis=1).astype("int8")

            group_flags = group_flags.reindex(sorted(group_flags.columns), axis=1)
            df["n_grupos_sinalizado"] = group_flags.sum(axis=1).astype("int8")

            long_df = group_flags.reset_index().melt(id_vars="index", var_name="grupo_id", value_name="ativo")
            long_df = long_df[long_df["ativo"] == 1]
            long_df["grupo_id"] = long_df["grupo_id"].astype("int64").astype("string")
            grouped = long_df.sort_values(["index", "grupo_id"]).groupby("index", sort=False)["grupo_id"].agg(",".join)
            df["grupos_detectaram"] = grouped.reindex(df.index, fill_value="")
        else:
            df["n_grupos_sinalizado"] = 0
            df["grupos_detectaram"] = ""
    else:
        df["n_grupos_sinalizado"] = 0
        df["grupos_detectaram"] = ""

    mont_series = df["mont_mi"] if "mont_mi" in df.columns else pd.Series([0.0] * len(df))
    if "score_r_pct" in df.columns:
        score_series = df["score_r_pct"]
    elif "signal" in df.columns:
        score_series = pd.to_numeric(df["signal"], errors="coerce").fillna(0.0) * 100.0
    else:
        score_series = pd.Series([0.0] * len(df))
    df["valor_ponderado_risco"] = pd.to_numeric(mont_series, errors="coerce").fillna(0.0) * (
        pd.to_numeric(score_series, errors="coerce").fillna(0.0) / 100.0
    )

    conn.register("tmp_fact_ensemble", df)
    conn.execute("CREATE OR REPLACE TABLE fact_ensemble AS SELECT * FROM tmp_fact_ensemble")


def _upsert_fact_ia(conn: Any) -> None:
    """Cria fato da análise IA com motivo, confiança e contextos serializados."""
    ia_path = _latest_file(ANALYZE_DIR.glob("analyze_ia_report_*.parquet"))
    if not ia_path.exists():
        conn.execute("CREATE TABLE IF NOT EXISTS fact_ia AS SELECT * FROM (SELECT 1 AS no_data) WHERE 1=0")
        return
    df = pd.read_parquet(ia_path)
    for col in ["score_r_pct", "confianca_ia", "mont_mi", "media", "mediana"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    conn.register("tmp_fact_ia", df)
    conn.execute("CREATE OR REPLACE TABLE fact_ia AS SELECT * FROM tmp_fact_ia")


def _upsert_dim_destino_bp(conn: Any) -> None:
    """Cria dimensão cadastral de destino com indicadores de completude."""
    if not BASE_BP_PATH.exists():
        conn.execute("CREATE TABLE IF NOT EXISTS dim_destino_bp AS SELECT * FROM (SELECT 1 AS no_data) WHERE 1=0")
        return

    df = pd.read_parquet(BASE_BP_PATH)
    for col in ["cpf_cnpj", "termo", "nome"]:
        if col not in df.columns:
            df[col] = ""
    df["cpf_cnpj_preenchido"] = df["cpf_cnpj"].astype("string").str.strip().ne("").astype("int8")
    df["termo_preenchido"] = df["termo"].astype("string").str.strip().ne("").astype("int8")
    df["nome_preenchido"] = df["nome"].astype("string").str.strip().ne("").astype("int8")
    df["completude_total"] = df[["cpf_cnpj_preenchido", "termo_preenchido", "nome_preenchido"]].sum(axis=1)

    conn.register("tmp_dim_destino_bp", df)
    conn.execute("CREATE OR REPLACE TABLE dim_destino_bp AS SELECT * FROM tmp_dim_destino_bp")


def _upsert_dim_grupo_modelo(conn: Any) -> None:
    """Cria dimensão estática de taxonomia dos modelos."""
    rows = []
    for model, grupo in _group_map().items():
        rows.append({"modelo": model, "grupo_id": grupo[0], "grupo_nome": grupo[1]})
    df = pd.DataFrame(rows).drop_duplicates().sort_values(["grupo_id", "modelo"]).reset_index(drop=True)
    conn.register("tmp_dim_grupo_modelo", df)
    conn.execute("CREATE OR REPLACE TABLE dim_grupo_modelo AS SELECT * FROM tmp_dim_grupo_modelo")


def _upsert_ref_component_context(conn: Any) -> None:
    """Cria referência de contexto IA por componente do dashboard."""
    rows = [asdict(item) for item in get_component_context_registry()]
    df = pd.DataFrame(rows)
    conn.register("tmp_ref_component_context", df)
    conn.execute("CREATE OR REPLACE TABLE ref_component_context AS SELECT * FROM tmp_ref_component_context")


def _upsert_fact_model_health(conn: Any) -> None:
    """Consolida metadados dos modelos a partir dos arquivos *_meta.json."""
    rows: list[dict[str, Any]] = []
    for meta_path in MODEL_ARTIFACTS_DIR.glob("*_meta.json"):
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        row: dict[str, Any] = {
            "arquivo": meta_path.name,
            "updated_at": datetime.fromtimestamp(meta_path.stat().st_mtime).isoformat(timespec="seconds"),
        }
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(value, (str, int, float, bool)) or value is None:
                    row[str(key)] = value
                else:
                    row[str(key)] = json.dumps(value, ensure_ascii=True, default=str)
        rows.append(row)

    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["arquivo", "updated_at"])
    conn.register("tmp_fact_model_health", df)
    conn.execute("CREATE OR REPLACE TABLE fact_model_health AS SELECT * FROM tmp_fact_model_health")


def _upsert_fact_pipeline_log(conn: Any, manifest: dict[str, Any], sources: dict[str, Path]) -> None:
    """Atualiza fato de execução do pipeline com leitura incremental por offset."""
    _upsert_jsonl_fact(
        conn,
        table_name="fact_pipeline_log",
        source_path=sources.get("pipeline_log", Path("__missing__")),
        offset_key="pipeline_log",
        manifest=manifest,
    )


def _upsert_fact_drift(conn: Any, manifest: dict[str, Any], sources: dict[str, Path]) -> None:
    """Atualiza fato de drift combinando log monitorado e métricas canônicas PSI/KS."""
    _upsert_jsonl_fact(
        conn,
        table_name="fact_drift_log",
        source_path=sources.get("drift_log", Path("__missing__")),
        offset_key="drift_log",
        manifest=manifest,
    )
    _rebuild_fact_drift(conn)


def _rebuild_fact_drift(conn: Any) -> None:
    """Reconstrói fact_drift a partir do log e de PSI/KS calculados no build."""
    log_df = pd.DataFrame()
    if _table_exists(conn, "fact_drift_log"):
        log_df = conn.execute("SELECT * FROM fact_drift_log").df()
        if not log_df.empty:
            if "timestamp" not in log_df.columns:
                log_df["timestamp"] = datetime.now().isoformat(timespec="seconds")
            if "feature" not in log_df.columns:
                log_df["feature"] = "log_event"
            if "psi" not in log_df.columns:
                log_df["psi"] = pd.NA
            if "ks" not in log_df.columns:
                log_df["ks"] = pd.NA
            if "source" not in log_df.columns:
                log_df["source"] = "log_monitor"
            if "period_ref" not in log_df.columns:
                log_df["period_ref"] = ""
            if "period_cmp" not in log_df.columns:
                log_df["period_cmp"] = ""

    calc_df = _compute_psi_ks_metrics(conn)
    if log_df.empty and calc_df.empty:
        out = pd.DataFrame(columns=["timestamp", "feature", "psi", "ks", "source", "period_ref", "period_cmp"])
    else:
        out = pd.concat([log_df, calc_df], ignore_index=True, sort=False)

    conn.register("tmp_fact_drift", out)
    conn.execute("CREATE OR REPLACE TABLE fact_drift AS SELECT * FROM tmp_fact_drift")


def _compute_psi_ks_metrics(conn: Any) -> pd.DataFrame:
    """Calcula PSI/KS entre os dois períodos mensais mais recentes de fact_ensemble."""
    if not _table_exists(conn, "fact_ensemble"):
        return pd.DataFrame(columns=["timestamp", "feature", "psi", "ks", "source", "period_ref", "period_cmp"])

    table_cols = {str(row[1]) for row in conn.execute("PRAGMA table_info('fact_ensemble')").fetchall()}
    date_candidates = ["data_lancto", "cos_data"]
    date_col = next((c for c in date_candidates if c in table_cols), "")
    if not date_col:
        return pd.DataFrame(columns=["timestamp", "feature", "psi", "ks", "source", "period_ref", "period_cmp"])

    feature_candidates: list[tuple[str, list[str]]] = [
        ("score_r_pct", ["score_r_pct", "score_r"]),
        ("mont_mi", ["mont_mi"]),
        ("valor_ponderado_risco", ["valor_ponderado_risco"]),
        ("n_grupos_sinalizado", ["n_grupos_sinalizado"]),
    ]

    selected_features: list[tuple[str, str]] = []
    for output_name, candidates in feature_candidates:
        source_name = next((c for c in candidates if c in table_cols), "")
        if source_name:
            selected_features.append((output_name, source_name))

    if not selected_features:
        return pd.DataFrame(columns=["timestamp", "feature", "psi", "ks", "source", "period_ref", "period_cmp"])

    select_parts = [f"date_trunc('month', {date_col}) AS periodo"]
    for output_name, source_name in selected_features:
        select_parts.append(f"{source_name} AS {output_name}")
    query = "SELECT " + ", ".join(select_parts) + f" FROM fact_ensemble WHERE {date_col} IS NOT NULL"
    base = conn.execute(query).df()
    if base.empty:
        return pd.DataFrame(columns=["timestamp", "feature", "psi", "ks", "source", "period_ref", "period_cmp"])

    base["periodo"] = pd.to_datetime(base["periodo"], errors="coerce")
    selected_names = [output_name for output_name, _source_name in selected_features]
    for col in selected_names:
        if col in base.columns:
            base[col] = pd.to_numeric(base[col], errors="coerce").fillna(0.0)
    base = base[base["periodo"].notna()].copy()
    if base.empty:
        return pd.DataFrame(columns=["timestamp", "feature", "psi", "ks", "source", "period_ref", "period_cmp"])

    periods = sorted(base["periodo"].dropna().unique())
    if len(periods) < 2:
        return pd.DataFrame(columns=["timestamp", "feature", "psi", "ks", "source", "period_ref", "period_cmp"])

    period_cmp = periods[-1]
    period_ref = periods[-2]
    ref_df = base[base["periodo"] == period_ref].copy()
    cmp_df = base[base["periodo"] == period_cmp].copy()
    if ref_df.empty or cmp_df.empty:
        return pd.DataFrame(columns=["timestamp", "feature", "psi", "ks", "source", "period_ref", "period_cmp"])

    features = selected_names
    rows: list[dict[str, Any]] = []
    stamp = datetime.now().isoformat(timespec="seconds")
    for feature in features:
        ref_values = pd.to_numeric(ref_df[feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        cmp_values = pd.to_numeric(cmp_df[feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(ref_values) < 20 or len(cmp_values) < 20:
            continue

        psi_value, ks_value = _psi_ks_from_arrays(ref_values, cmp_values)
        rows.append(
            {
                "timestamp": stamp,
                "feature": feature,
                "psi": psi_value,
                "ks": ks_value,
                "source": "build_calc",
                "period_ref": pd.Timestamp(period_ref).strftime("%Y-%m"),
                "period_cmp": pd.Timestamp(period_cmp).strftime("%Y-%m"),
            }
        )

    return pd.DataFrame(rows)


def _psi_ks_from_arrays(ref_values: np.ndarray, cmp_values: np.ndarray) -> tuple[float, float]:
    """Calcula par PSI/KS para duas amostras numéricas."""
    eps = 1e-9

    quantiles = np.linspace(0.0, 1.0, 11)
    bins = np.unique(np.quantile(ref_values, quantiles))
    if bins.size < 3:
        low = float(min(np.min(ref_values), np.min(cmp_values))) - 1e-6
        high = float(max(np.max(ref_values), np.max(cmp_values))) + 1e-6
        bins = np.array([low, (low + high) / 2.0, high], dtype=float)

    ref_hist, _ = np.histogram(ref_values, bins=bins)
    cmp_hist, _ = np.histogram(cmp_values, bins=bins)
    ref_pct = ref_hist / max(float(ref_hist.sum()), eps)
    cmp_pct = cmp_hist / max(float(cmp_hist.sum()), eps)
    psi = float(np.sum((cmp_pct - ref_pct) * np.log((cmp_pct + eps) / (ref_pct + eps))))

    ref_sorted = np.sort(ref_values)
    cmp_sorted = np.sort(cmp_values)
    all_values = np.sort(np.unique(np.concatenate([ref_sorted, cmp_sorted])))
    ref_cdf = np.searchsorted(ref_sorted, all_values, side="right") / max(len(ref_sorted), 1)
    cmp_cdf = np.searchsorted(cmp_sorted, all_values, side="right") / max(len(cmp_sorted), 1)
    ks = float(np.max(np.abs(ref_cdf - cmp_cdf)))

    return psi, ks


def _upsert_jsonl_fact(conn: Any, table_name: str, source_path: Path, offset_key: str, manifest: dict[str, Any]) -> None:
    """Aplica upsert incremental em tabela fato originada de JSONL."""
    if not source_path.exists():
        conn.execute(f"CREATE TABLE IF NOT EXISTS {table_name} AS SELECT * FROM (SELECT 1 AS no_data) WHERE 1=0")
        return

    if not _table_exists(conn, table_name):
        rows = _read_jsonl(source_path)
        df = pd.DataFrame(rows)
        conn.register("tmp_jsonl_full", df)
        conn.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM tmp_jsonl_full")
        return

    prev_offset = int(manifest.get("offsets", {}).get(offset_key, 0) or 0)
    file_size = source_path.stat().st_size
    if prev_offset <= 0 or prev_offset > file_size:
        rows = _read_jsonl(source_path)
        df = pd.DataFrame(rows)
        conn.register("tmp_jsonl_reset", df)
        conn.execute(f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM tmp_jsonl_reset")
        return

    delta_rows = _read_jsonl(source_path, start_offset=prev_offset)
    if not delta_rows:
        return

    delta_df = pd.DataFrame(delta_rows)
    conn.register("tmp_jsonl_delta", delta_df)
    conn.execute(f"INSERT INTO {table_name} SELECT * FROM tmp_jsonl_delta")


def _read_jsonl(path: Path, start_offset: int = 0) -> list[dict[str, Any]]:
    """Lê JSONL do arquivo a partir de um offset em bytes."""
    rows: list[dict[str, Any]] = []
    with path.open("rb") as fh:
        if start_offset > 0:
            fh.seek(start_offset)
        for raw in fh:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except Exception:
                payload = {"raw": line}
            rows.append(payload)
    return rows


def _table_exists(conn: Any, table_name: str) -> bool:
    """Verifica existência de tabela no DuckDB."""
    query = "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?"
    return int(conn.execute(query, [table_name]).fetchone()[0]) > 0


def _upsert_fact_test_coverage(conn: Any) -> None:
    """Extrai percentual global de cobertura do relatório HTML do pytest-cov."""
    coverage_path_tests = TESTS_DIR / "coverage_html" / "index.html"
    coverage_path_log = LOG_DIR / "coverage_html" / "index.html"
    coverage_path = coverage_path_log if coverage_path_log.exists() else coverage_path_tests
    rows: list[dict[str, Any]] = []
    if coverage_path.exists():
        content = coverage_path.read_text(encoding="utf-8", errors="ignore")
        match = re.search(r"<span class=\"pc_cov\">\s*([0-9]+(?:\.[0-9]+)?)%\s*</span>", content)
        if match:
            rows.append(
                {
                    "modulo": "global",
                    "coverage_pct": float(match.group(1)),
                    "captured_at": datetime.fromtimestamp(coverage_path.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )

        # Linhas por arquivo/módulo no HTML do pytest-cov.
        module_pattern = re.compile(
            r"<tr[^>]*>\s*<td[^>]*class=\"name left\"[^>]*>\s*<a[^>]*>(.*?)</a>.*?"
            r"<td[^>]*class=\"right\"[^>]*>\s*([0-9]+(?:\.[0-9]+)?)%\s*</td>",
            re.DOTALL,
        )
        for module_name, pct in module_pattern.findall(content):
            cleaned = re.sub(r"<[^>]+>", "", module_name).strip()
            if not cleaned:
                continue
            rows.append(
                {
                    "modulo": cleaned,
                    "coverage_pct": float(pct),
                    "captured_at": datetime.fromtimestamp(coverage_path.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["modulo", "coverage_pct", "captured_at"])
    conn.register("tmp_fact_test_coverage", df)
    conn.execute("CREATE OR REPLACE TABLE fact_test_coverage AS SELECT * FROM tmp_fact_test_coverage")


def _upsert_ref_ruler_scaler(conn: Any) -> None:
    """Consolida referências de escala/normalização dos artefatos JSON."""
    rows: list[dict[str, Any]] = []
    for path in [MODEL_ARTIFACTS_DIR / "ruler.json", MODEL_ARTIFACTS_DIR / "tcnautoencoder_scaler.json"]:
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(payload, dict):
            for key, value in payload.items():
                rows.append(
                    {
                        "arquivo": path.name,
                        "feature": str(key),
                        "payload_json": json.dumps(value, ensure_ascii=True, default=str),
                    }
                )
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["arquivo", "feature", "payload_json"])
    conn.register("tmp_ref_ruler_scaler", df)
    conn.execute("CREATE OR REPLACE TABLE ref_ruler_scaler AS SELECT * FROM tmp_ref_ruler_scaler")


def _group_map() -> dict[str, tuple[int, str]]:
    """Retorna taxonomia de grupo funcional por modelo."""
    return {
        "ecod": (1, "Distribuição / Probabilidade"),
        "hbos": (1, "Distribuição / Probabilidade"),
        "copod": (1, "Distribuição / Probabilidade"),
        "kdeadaptive": (1, "Distribuição / Probabilidade"),
        "gmm": (1, "Distribuição / Probabilidade"),
        "benfordregression": (1, "Distribuição / Probabilidade"),
        "lof": (2, "Distância / Vizinhança"),
        "knn": (2, "Distância / Vizinhança"),
        "fastabod": (2, "Distância / Vizinhança"),
        "mcd": (2, "Distância / Vizinhança"),
        "isoforest": (3, "Isolamento"),
        "eif": (3, "Isolamento"),
        "autoencoder": (4, "Reconstrução Neural"),
        "tcnautoencoder": (4, "Reconstrução Neural"),
        "iqr": (5, "Faixa Estatística"),
    }


def _write_health_report(path: Path, db_path: Path, manifest: dict[str, Any]) -> None:
    """Escreve relatório HTML simples de saúde da carga analítica."""
    changed = manifest.get("changed_files", [])
    changed_html = "".join(f"<li>{item}</li>" for item in changed) or "<li>nenhum arquivo alterado</li>"
    html = f"""<!DOCTYPE html>
<html lang=\"pt-BR\">
<head><meta charset=\"utf-8\"><title>Health Check Dashboard2</title></head>
<body>
<h1>Health Check Dashboard2</h1>
<p><strong>Atualizado em:</strong> {manifest.get('updated_at','')}</p>
<p><strong>Base analítica:</strong> {db_path}</p>
<h2>Arquivos alterados</h2>
<ul>{changed_html}</ul>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    ensure_dashboard_db(force_rebuild=False)
