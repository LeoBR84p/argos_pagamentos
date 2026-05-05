from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Iterable
import re

import numpy as np
import pandas as pd
from config import (
    MIN_MODELS_FOR_ANALYZE_IA,
)
from helpers import _format_brl_series
import pyarrow.parquet as pq
from paths import (
    AUTOENCODER_OUTPUT_PARQUET_PATH,
    BENFORDREGRESSION_OUTPUT_PARQUET_PATH,
    COPOD_OUTPUT_PARQUET_PATH,
    ECOD_OUTPUT_PARQUET_PATH,
    EIF_OUTPUT_PARQUET_PATH,
    FABOD_OUTPUT_PARQUET_PATH,
    GMM_OUTPUT_PARQUET_PATH,
    HBOS_OUTPUT_PARQUET_PATH,
    IQR_OUTPUT_PARQUET_PATH,
    ISOFOREST_OUTPUT_PARQUET_PATH,
    KDEADAPTIVE_OUTPUT_PARQUET_PATH,
    KNN_OUTPUT_PARQUET_PATH,
    LOF_OUTPUT_PARQUET_PATH,
    MCD_OUTPUT_PARQUET_PATH,
    OUTPUT_DIR as PATHS_OUTPUT_DIR,
    PANEL_SCORE_PATH,
    TCN_AUTOENCODER_OUTPUT_PARQUET_PATH,
)


_RUNTIME_ROOT = os.getenv("CONTABIL_RUNTIME_ROOT", "").strip()
if _RUNTIME_ROOT:
    ROOT_DIR = Path(_RUNTIME_ROOT).resolve()
else:
    ROOT_DIR = Path(__file__).resolve().parents[1]
    
OUTPUT_DIR = PATHS_OUTPUT_DIR if PATHS_OUTPUT_DIR.exists() else ROOT_DIR / "output"
SCORE_PATH = PANEL_SCORE_PATH
REQUIRED_SCORE_COLUMNS = ("id", "emp", "no_doc", "data_lancto")
REQUIRED_MODEL_OUTPUT_COLUMNS = ("no_doc",)

KEY_COLUMNS = ["emp", "no_doc", "data_lancto_key"]
BASE_ANALYSIS_COLUMNS = [
    "id",
    "emp",
    "no_doc",
    "tipo_doc",
    "destino",
    "area_depto",
    "data_lancto",
    "mont_mi",
    "mont_mi_z",
]
SCORE_EXTRA_COLUMNS = [
    "dias_ultimo",
    "e_primeiro",
    "tipo_doc_hot",
    "sin_data",
    "cos_data",
    "log1p_var_median_3m",
]
MODEL_OUTPUT_PATHS: dict[str, Path] = {
    "iqr": IQR_OUTPUT_PARQUET_PATH,
    "isoforest": ISOFOREST_OUTPUT_PARQUET_PATH,
    "lof": LOF_OUTPUT_PARQUET_PATH,
    "autoencoder": AUTOENCODER_OUTPUT_PARQUET_PATH,
    "tcnautoencoder": TCN_AUTOENCODER_OUTPUT_PARQUET_PATH,
    "ecod": ECOD_OUTPUT_PARQUET_PATH,
    "hbos": HBOS_OUTPUT_PARQUET_PATH,
    "copod": COPOD_OUTPUT_PARQUET_PATH,
    "benfordregression": BENFORDREGRESSION_OUTPUT_PARQUET_PATH,
    "kdeadaptive": KDEADAPTIVE_OUTPUT_PARQUET_PATH,
    "eif": EIF_OUTPUT_PARQUET_PATH,
    "knn": KNN_OUTPUT_PARQUET_PATH,
    "fastabod": FABOD_OUTPUT_PARQUET_PATH,
    "mcd": MCD_OUTPUT_PARQUET_PATH,
    "gmm": GMM_OUTPUT_PARQUET_PATH,
}


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    source_file: str


ENSEMBLE_MODELS: list[ModelSpec] = [
    ModelSpec("iqr", "_iqr.py"),
    ModelSpec("isoforest", "_isoforest.py"),
    ModelSpec("lof", "_lof.py"),
    ModelSpec("autoencoder", "_autoencoder.py"),
    ModelSpec("tcnautoencoder", "_tcnautoencoder.py"),
    ModelSpec("ecod", "_ecod.py"),
    ModelSpec("hbos", "_hbos.py"),
    ModelSpec("copod", "_copod.py"),
    ModelSpec("benfordregression", "_benfordregression.py"),
    ModelSpec("kdeadaptive", "_kdeadaptive.py"),
    ModelSpec("eif", "_eif.py"),
    ModelSpec("knn", "_knn.py"),
    ModelSpec("fastabod", "_fastabod.py"),
    ModelSpec("mcd", "_mcd.py"),
    ModelSpec("gmm", "_gmm.py"),
]

FLAG_COLUMNS = [f"atipico_{model.model_name}" for model in ENSEMBLE_MODELS]
DEGREE_COLUMNS = [f"atipico_degree_{model.model_name}" for model in ENSEMBLE_MODELS]


def main() -> None:
    """Executa o fluxo principal deste modulo."""
    args = _parse_args()
    min_models = max(1, int(args.k))
    phi = _clamp01(float(args.phi))

    models = sorted_models_by_source_file(ENSEMBLE_MODELS)
    total_score_rows, no_doc_total_counts, score_df = load_score_baseline()
    total_unique_no_doc = int(len(no_doc_total_counts))

    coverage_by_model = pd.Series(0, index=no_doc_total_counts.index, dtype="int16")
    model_votes_by_no_doc: dict[str, pd.Series] = {}
    summary_rows: list[dict[str, Any]] = []

    for spec in models:
        output_path = find_latest_model_output(spec.model_name)
        atyp_rows, model_no_doc_counts, _model_ids = load_output_rows_and_no_doc_counts(output_path)
        atyp_pct = (atyp_rows * 100.0 / total_score_rows) if total_score_rows > 0 else 0.0

        aligned_counts = model_no_doc_counts.reindex(no_doc_total_counts.index, fill_value=0)
        model_vote_no_doc = aligned_counts.gt(0)
        model_votes_by_no_doc[spec.model_name] = model_vote_no_doc
        coverage_by_model = coverage_by_model.add(model_vote_no_doc.astype("int16"), fill_value=0).astype("int16")

        unique_no_doc = int(len(model_no_doc_counts))
        total_unique_score_no_doc = total_unique_no_doc
        unique_no_doc_pct = (unique_no_doc * 100.0 / total_unique_score_no_doc) if total_unique_score_no_doc > 0 else 0.0

        summary_rows.append(
            {
                "model": spec.model_name,
                "source": spec.source_file,
                "output_file": output_path.name,
                "atypical_rows": atyp_rows,
                "atypical_pct_vs_score": atyp_pct,
                "unique_no_doc": unique_no_doc,
                "unique_no_doc_pct": unique_no_doc_pct,
            }
        )

    print("=" * 130)
    print("OUTCOME READER - REGISTROS ATIPICOS POR MODELO")
    print("=" * 130)
    print(f"Total de registros no PAINEL_FIT: {total_score_rows:,}")
    print()

    COL = {
        "modelo":      18,
        "arquivo_py":  24,
        "output_usado":24,
        "atipicos":    14,
        "% atipicos":  12,
        "no_doc(s)":   12,
        "% no_doc":    10,
    }
    sep = "+" + "+".join("-" * (w + 2) for w in COL.values()) + "+"
    hdr = "| " + " | ".join(k.center(w) for k, w in COL.items()) + " |"
    print(sep)
    print(hdr)
    print(sep.replace("-", "="))
    for row in summary_rows:
        cells = [
            str(row["model"]).ljust(COL["modelo"]),
            str(row["source"]).ljust(COL["arquivo_py"]),
            str(row["output_file"]).ljust(COL["output_usado"]),
            f"{int(row['atypical_rows']):,}".rjust(COL["atipicos"]),
            f"{float(row['atypical_pct_vs_score']):.4f}%".rjust(COL["% atipicos"]),
            f"{int(row['unique_no_doc']):,}".rjust(COL["no_doc(s)"]),
            f"{float(row['unique_no_doc_pct']):.2f}%".rjust(COL["% no_doc"]),
        ]
        print("| " + " | ".join(cells) + " |")
    print(sep)
    print("=" * 130)
    print("NO_DOCS COM VOTO ATIPICO POR MODELO (COBERTURA CUMULATIVA)")
    print("=" * 130)
    print("criterio: no_doc com pelo menos 1 registro atipico em >= k modelos")
    print()

    print(f"++ Total de no_doc(s) unicos no score: {total_unique_no_doc:,} ++")
    print()
    model_count = len(models)
    for k in range(1, model_count + 1):
        n_docs = int((coverage_by_model >= k).sum())
        pct = (n_docs * 100.0 / total_unique_no_doc) if total_unique_no_doc > 0 else 0.0
        print(f">= {k:2d} modelo(s): {n_docs:,} no_doc(s) ({pct:.2f}%)")

    print()
    print("=" * 130)
    print("CSV PARA ANALYZE_IA")
    print("=" * 130)
    model_wi = _compute_model_wi_scores(
        models=models,
        fully_atypical_by_model=model_votes_by_no_doc,
        coverage_by_model=coverage_by_model,
        total_unique_no_doc=total_unique_no_doc,
    )
    score_r_by_no_doc = _compute_score_r_by_no_doc(
        model_wi=model_wi,
        fully_atypical_by_model=model_votes_by_no_doc,
        phi=phi,
    )
    if args.only_prints:
        qualified_no_doc = coverage_by_model[coverage_by_model >= int(min_models)].index
        selected_no_doc = int(len(qualified_no_doc))
        period = _build_period_tag(score_df)
        output_path = OUTPUT_DIR / f"analyze_ia_{period}.csv"
        print(
            f"(sem salvar) {output_path} | criterio: registros com voto atipico em >= {min_models} modelos | "
            f"no_doc selecionados: {selected_no_doc:,} | score_r_phi={phi:.2f}"
        )
    else:
        output_path, selected_no_doc = _export_analyze_ia_csv(
            score_df,
            coverage_by_model,
            score_r_by_no_doc,
            min_models=min_models,
        )
        analysis_parquet, analysis_csv, analysis_rows = _export_analise_outputs()
        print(
            f"Gerado: {output_path} | criterio: registros com voto atipico em >= {min_models} modelos | "
            f"no_doc selecionados: {selected_no_doc:,} | score_r_phi={phi:.2f}"
        )
        print(
            f"Gerado: {analysis_parquet} e {analysis_csv} | "
            f"criterio ensemble >= 4 modelo(s) | linhas={analysis_rows:,}"
        )


# ── Helpers ──────────────────────────────────────────────────────────────────


def _normalize_text_series(series: pd.Series) -> pd.Series:
    """Normaliza uma serie textual removendo espacos e garantindo representacao em string."""
    return series.astype(str).str.strip()


def _canonical_doc_number(value: Any) -> str:
    """Padroniza o numero do documento para comparacao e agregacao consistentes."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if re.fullmatch(r"[-+]?\d+(\.0+)?", text):
        text = re.sub(r"\.0+$", "", text)
    return text


def _validate_required_columns(available: set[str], required: tuple[str, ...], label: str) -> None:
    """Valida colunas obrigatorias e levanta erro claro para facilitar diagnostico de schema."""
    missing = [col for col in required if col not in available]
    if missing:
        available_sorted = ", ".join(sorted(available))
        raise KeyError(
            f"Colunas obrigatorias ausentes em {label}: {missing}. "
            f"Colunas disponiveis: [{available_sorted}]"
        )


def find_latest_model_output(model_name: str) -> Path:
    """Localiza o arquivo de output mais recente de um modelo no diretorio de saida."""
    candidates = [
        OUTPUT_DIR / f"{model_name}.parquet",
        OUTPUT_DIR / f"{model_name}.csv",
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        raise FileNotFoundError(f"Nenhum output encontrado para modelo '{model_name}'.")
    return max(existing, key=lambda p: p.stat().st_mtime_ns)


def load_output_rows_and_no_doc_counts(path: Path) -> tuple[int, pd.Series, pd.Series]:
    """Carrega o output do modelo e retorna total de linhas atipicas e contagens por no_doc."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        parquet_file = pq.ParquetFile(path)
        row_count = int(parquet_file.metadata.num_rows)
        schema_cols = set(parquet_file.schema_arrow.names)
        _validate_required_columns(schema_cols, REQUIRED_MODEL_OUTPUT_COLUMNS, f"output modelo {path.name}")
        if row_count > 0:
            read_cols = [c for c in ["id", "no_doc", "atipico"] if c in schema_cols]
            df = pd.read_parquet(path, columns=read_cols)
        else:
            df = pd.DataFrame(columns=["id", "no_doc", "atipico"])
    elif suffix == ".csv":
        if path.stat().st_size == 0:
            return 0, pd.Series(dtype="int64"), pd.Series(dtype="string")
        header_df = pd.read_csv(path, sep=";", encoding="utf-8-sig", nrows=0)
        available = set(str(c) for c in header_df.columns)
        _validate_required_columns(available, REQUIRED_MODEL_OUTPUT_COLUMNS, f"output modelo {path.name}")
        read_cols = [c for c in ["id", "no_doc", "atipico"] if c in available]
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig", usecols=read_cols, low_memory=False)
        row_count = int(len(df))
    else:
        raise ValueError(f"Formato nao suportado: {path}")

    if row_count == 0:
        return 0, pd.Series(dtype="int64"), pd.Series(dtype="string")

    if "atipico" in df.columns:
        atipico_mask = pd.to_numeric(df["atipico"], errors="coerce").fillna(0).eq(1)
        df = df.loc[atipico_mask, :].copy()
        row_count = int(len(df))
        if row_count == 0:
            return 0, pd.Series(dtype="int64"), pd.Series(dtype="string")

    df["no_doc"] = _normalize_text_series(df["no_doc"])
    no_doc_counts = df.groupby("no_doc", dropna=False).size().astype("int64")
    if "id" in df.columns:
        atypical_ids = df["id"].apply(_canonical_doc_number)
        atypical_ids = atypical_ids[atypical_ids != ""]
    else:
        atypical_ids = pd.Series(dtype="string")
    return row_count, no_doc_counts, atypical_ids


def load_score_baseline() -> tuple[int, pd.Series, pd.DataFrame]:
    """Carrega o painel_score e calcula as contagens base por no_doc."""
    if not SCORE_PATH.exists():
        raise FileNotFoundError(f"Arquivo de score nao encontrado: {SCORE_PATH}")

    score_schema = set(pq.ParquetFile(SCORE_PATH).schema_arrow.names)
    _validate_required_columns(score_schema, REQUIRED_SCORE_COLUMNS, f"painel score {SCORE_PATH.name}")

    score_df = pd.read_parquet(SCORE_PATH, columns=list(REQUIRED_SCORE_COLUMNS))
    score_df["id"] = score_df["id"].apply(_canonical_doc_number)
    score_df = score_df[score_df["id"] != ""].copy()
    score_df["emp"] = _normalize_text_series(score_df["emp"])
    score_df["no_doc"] = _normalize_text_series(score_df["no_doc"])
    score_df["data_lancto"] = pd.to_datetime(score_df["data_lancto"], errors="coerce", dayfirst=True)
    total_rows = int(len(score_df))
    no_doc_total_counts = score_df.groupby("no_doc", dropna=False).size().astype("int64")
    return total_rows, no_doc_total_counts, score_df


def _build_period_tag(score_df: pd.DataFrame) -> str:
    """Monta a tag de periodo (AAAAMM-AAAAMM) a partir das datas do score."""
    valid_dates = score_df["data_lancto"].dropna()
    if valid_dates.empty:
        return "sem_periodo"
    start = valid_dates.min().strftime("%Y%m")
    end = valid_dates.max().strftime("%Y%m")
    return f"{start}-{end}"


def _export_analyze_ia_csv(
    score_df: pd.DataFrame,
    coverage_by_model: pd.Series,
    score_r_by_no_doc: dict[str, float],
    min_models: int,
) -> tuple[Path, int]:
    # Mesmo criterio exibido no print: no_doc com pelo menos um registro
    # atipico em >= k modelos.
    """Exporta analyze ia csv."""
    qualified_no_doc = coverage_by_model[coverage_by_model >= int(min_models)].index
    selected = score_df[score_df["no_doc"].isin(qualified_no_doc)].copy()

    out = selected[["emp", "no_doc", "data_lancto"]].copy()
    out["score_r_pct"] = out["no_doc"].map(lambda doc: round(score_r_by_no_doc.get(str(doc).strip(), 0.0) * 100.0, 2))
    out["data_lancto"] = pd.to_datetime(out["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")
    out["score_r_pct"] = _format_brl_series(out["score_r_pct"])
    out = out.dropna(subset=["data_lancto"]).drop_duplicates().reset_index(drop=True)

    period = _build_period_tag(score_df)
    output_path = OUTPUT_DIR / f"analyze_ia_{period}.csv"
    out.to_csv(output_path, sep=";", encoding="utf-8", index=False)
    return output_path, int(len(qualified_no_doc))


def _export_analise_outputs() -> tuple[Path, Path, int]:
    """Gera output/analise_[periodo].parquet e csv consolidando sinais de todos os modelos."""
    score_df = _load_score_analysis_frame()
    model_frames = _load_all_model_frames()
    qualified_keys = _select_qualified_keys_for_analysis(model_frames, min_models=4)
    scoped_score_df = _filter_by_keys(score_df, qualified_keys)
    scoped_models = {name: _filter_by_keys(df, qualified_keys) for name, df in model_frames.items()}

    consolidated = _assemble_analysis_output(scoped_score_df, scoped_models)
    consolidated, _ = _apply_totally_atypical_rule(consolidated)
    consolidated = _add_degree_percentiles(consolidated)
    consolidated = _sort_analysis_output(consolidated)

    period = _build_period_tag(score_df)
    out_parquet = OUTPUT_DIR / f"analise_{period}.parquet"
    out_csv = OUTPUT_DIR / f"analise_{period}.csv"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    consolidated.to_parquet(out_parquet, index=False, engine="pyarrow", compression="snappy")
    _save_analysis_csv_brl(consolidated, out_csv)
    return out_parquet, out_csv, int(len(consolidated))


def _load_score_analysis_frame() -> pd.DataFrame:
    """Carrega e normaliza o PAINEL_FIT para uso na montagem da análise consolidada."""
    if not SCORE_PATH.exists():
        raise FileNotFoundError(f"Arquivo de score nao encontrado: {SCORE_PATH}")

    available = set(pq.ParquetFile(SCORE_PATH).schema_arrow.names)
    desired = [col for col in BASE_ANALYSIS_COLUMNS + SCORE_EXTRA_COLUMNS if col in available]
    required_min = {"id", "emp", "no_doc", "data_lancto", "destino", "area_depto", "mont_mi"}
    if not required_min.issubset(set(desired)):
        missing = sorted(required_min - set(desired))
        raise KeyError(f"PAINEL_FIT sem colunas minimas para analise consolidada: {missing}")

    df = pd.read_parquet(SCORE_PATH, columns=desired)
    df["id"] = df["id"].apply(_canonical_doc_number)
    df = df[df["id"] != ""].copy()
    df["emp"] = _normalize_text_series(df["emp"])
    df["no_doc"] = _normalize_text_series(df["no_doc"])
    df["destino"] = _normalize_text_series(df["destino"])
    df["area_depto"] = _normalize_text_series(df["area_depto"])
    df["data_lancto"] = pd.to_datetime(df["data_lancto"], errors="coerce", dayfirst=True).dt.normalize()
    df = df.dropna(subset=["data_lancto"]).copy()
    df["data_lancto_key"] = df["data_lancto"]
    return df


def _load_all_model_frames() -> dict[str, pd.DataFrame]:
    """Carrega e normaliza os outputs de todos os modelos para compor a análise consolidada."""
    out: dict[str, pd.DataFrame] = {}
    for spec in ENSEMBLE_MODELS:
        model_name = spec.model_name
        model_path = MODEL_OUTPUT_PATHS[model_name]
        if not model_path.exists():
            raise FileNotFoundError(f"Output ausente para modelo '{model_name}': {model_path}")
        out[model_name] = _load_model_analysis_frame(model_path, model_name)
    return out


def _load_model_analysis_frame(path: Path, model_name: str) -> pd.DataFrame:
    """Carrega e normaliza um output de modelo com as colunas necessárias para consolidação."""
    available = set(pq.ParquetFile(path).schema_arrow.names)
    desired = [
        col
        for col in ["id", "emp", "no_doc", "data_lancto", "atipico", "atipico_degree", "avg", "median", "upper_bound", "lower_bound"]
        if col in available
    ]
    required = {"id", "emp", "no_doc", "data_lancto"}
    if not required.issubset(set(desired)):
        missing = sorted(required - set(desired))
        raise KeyError(f"output do modelo '{model_name}' sem colunas minimas: {missing}")

    df = pd.read_parquet(path, columns=desired)
    df["id"] = df["id"].apply(_canonical_doc_number)
    df = df[df["id"] != ""].copy()
    df["emp"] = _normalize_text_series(df["emp"])
    df["no_doc"] = _normalize_text_series(df["no_doc"])
    df["data_lancto"] = pd.to_datetime(df["data_lancto"], errors="coerce", dayfirst=True).dt.normalize()
    df = df.dropna(subset=["data_lancto"]).copy()
    df["data_lancto_key"] = df["data_lancto"]
    if "atipico" in df.columns:
        df = df[pd.to_numeric(df["atipico"], errors="coerce").fillna(0).eq(1)].copy()
    if "atipico_degree" in df.columns:
        df["atipico_degree"] = pd.to_numeric(df["atipico_degree"], errors="coerce")
    return df


def _select_qualified_keys_for_analysis(model_frames: dict[str, pd.DataFrame], min_models: int) -> pd.DataFrame:
    """Seleciona chaves emp/no_doc/data_lancto com voto em pelo menos min_models modelos."""
    key_rows: list[pd.DataFrame] = []
    for model_name, model_df in model_frames.items():
        keys = model_df.loc[:, KEY_COLUMNS].drop_duplicates().copy()
        keys["model"] = model_name
        key_rows.append(keys)

    if not key_rows:
        return pd.DataFrame(columns=KEY_COLUMNS)

    key_union = pd.concat(key_rows, axis=0, ignore_index=True)
    key_counts = key_union.groupby(KEY_COLUMNS, as_index=False).agg(model_count=("model", "nunique"))
    return key_counts.loc[key_counts["model_count"] >= int(min_models), KEY_COLUMNS].copy()


def _filter_by_keys(df: pd.DataFrame, keys_df: pd.DataFrame) -> pd.DataFrame:
    """Filtra um dataframe pelas chaves emp/no_doc/data_lancto normalizadas."""
    if len(df) == 0 or len(keys_df) == 0:
        return df.iloc[0:0].copy()
    return df.merge(keys_df, on=KEY_COLUMNS, how="inner")


def _assemble_analysis_output(score_df: pd.DataFrame, model_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Monta o dataframe consolidado final com flags e graus por modelo."""
    base_cols = [col for col in BASE_ANALYSIS_COLUMNS + SCORE_EXTRA_COLUMNS if col in score_df.columns]
    out = score_df.loc[:, base_cols].copy()

    avg_median = _build_avg_median_reference_by_id(model_frames)
    iqr_bounds = _build_iqr_bounds_by_id(model_frames.get("iqr", pd.DataFrame()))
    out = out.merge(avg_median, on="id", how="left")
    out = out.merge(iqr_bounds, on="id", how="left")

    flag_cols_present: list[str] = []
    for spec in ENSEMBLE_MODELS:
        model_name = spec.model_name
        model_df = model_frames.get(model_name, pd.DataFrame())
        feature_df = _build_model_flags_degree_by_id(model_df, model_name)
        out = out.merge(feature_df, on="id", how="left")
        flag_col = f"atipico_{model_name}"
        if flag_col in out.columns:
            flag_cols_present.append(flag_col)

    for col in FLAG_COLUMNS:
        if col not in out.columns:
            out[col] = 0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int8")

    for col in DEGREE_COLUMNS + ["avg", "median", "upper_bound", "lower_bound"]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    out["signal"] = out[flag_cols_present].max(axis=1).astype("int8") if flag_cols_present else 0
    return out


def _build_model_flags_degree_by_id(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Gera colunas atipico_<modelo> e atipico_degree_<modelo> agregadas por id."""
    flag_col = f"atipico_{model_name}"
    degree_col = f"atipico_degree_{model_name}"
    if len(df) == 0:
        return pd.DataFrame(columns=["id", flag_col, degree_col])

    out = pd.DataFrame({"id": df["id"].astype(str)})
    out[flag_col] = 1
    if "atipico_degree" in df.columns:
        out[degree_col] = pd.to_numeric(df["atipico_degree"], errors="coerce")
    elif model_name == "iqr" and "iqr" in df.columns:
        out[degree_col] = pd.to_numeric(df["iqr"], errors="coerce")
    else:
        out[degree_col] = 0.0
    return out.groupby("id", as_index=False).max()


def _build_avg_median_reference_by_id(model_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Consolida avg/median por id priorizando valores do IQR quando disponíveis."""
    refs: list[pd.DataFrame] = []
    for model_name, frame in model_frames.items():
        if len(frame) == 0 or "avg" not in frame.columns or "median" not in frame.columns:
            continue
        part = frame[["id", "avg", "median"]].copy()
        part["avg"] = pd.to_numeric(part["avg"], errors="coerce")
        part["median"] = pd.to_numeric(part["median"], errors="coerce")
        part["source"] = model_name
        refs.append(part)

    if not refs:
        return pd.DataFrame(columns=["id", "avg", "median"])

    all_refs = pd.concat(refs, axis=0, ignore_index=True)
    iqr = all_refs[all_refs["source"] == "iqr"].groupby("id", as_index=False)[["avg", "median"]].mean()
    others = all_refs[all_refs["source"] != "iqr"].groupby("id", as_index=False)[["avg", "median"]].mean()
    if len(iqr) == 0:
        return others
    if len(others) == 0:
        return iqr
    merged = others.merge(iqr, on="id", how="outer", suffixes=("_other", "_iqr"))
    merged["avg"] = merged["avg_iqr"].combine_first(merged["avg_other"])
    merged["median"] = merged["median_iqr"].combine_first(merged["median_other"])
    return merged[["id", "avg", "median"]].copy()


def _build_iqr_bounds_by_id(iqr_df: pd.DataFrame) -> pd.DataFrame:
    """Consolida upper_bound/lower_bound por id a partir do output de IQR."""
    if len(iqr_df) == 0:
        return pd.DataFrame(columns=["id", "upper_bound", "lower_bound"])
    if "upper_bound" not in iqr_df.columns or "lower_bound" not in iqr_df.columns:
        return pd.DataFrame(columns=["id", "upper_bound", "lower_bound"])
    out = iqr_df[["id", "upper_bound", "lower_bound"]].copy()
    out["upper_bound"] = pd.to_numeric(out["upper_bound"], errors="coerce")
    out["lower_bound"] = pd.to_numeric(out["lower_bound"], errors="coerce")
    return out.groupby("id", as_index=False).max()


def _apply_totally_atypical_rule(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Mantém apenas grupos onde todos os registros têm signal=1."""
    if len(df) == 0:
        return df, 0

    group_cols = ["emp", "no_doc", "data_lancto"]
    signal_by_group = df.groupby(group_cols, as_index=False, dropna=False).agg(group_all_signal_1=("signal", "min"))
    valid_groups = signal_by_group.loc[signal_by_group["group_all_signal_1"] == 1, group_cols]
    groups_before = int(signal_by_group.shape[0])
    groups_after = int(valid_groups.shape[0])
    filtered = df.merge(valid_groups, on=group_cols, how="inner")
    return filtered, max(groups_before - groups_after, 0)


def _add_degree_percentiles(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona percentis dos graus por modelo somente nos registros com flag ativa."""
    out = df.copy()
    for spec in ENSEMBLE_MODELS:
        flag_col = f"atipico_{spec.model_name}"
        degree_col = f"atipico_degree_{spec.model_name}"
        norm_col = f"{degree_col}_pct"
        out[norm_col] = 0.0
        if flag_col not in out.columns or degree_col not in out.columns:
            continue
        active_mask = pd.to_numeric(out[flag_col], errors="coerce").fillna(0).astype("int8") == 1
        if int(active_mask.sum()) == 0:
            continue
        active_values = pd.to_numeric(out.loc[active_mask, degree_col], errors="coerce").dropna()
        if len(active_values) == 0:
            continue
        percentiles = active_values.rank(method="average", pct=True).astype("float64")
        out.loc[percentiles.index, norm_col] = percentiles.to_numpy(dtype="float64", copy=False)
    return out


def _sort_analysis_output(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena saída consolidada priorizando maior quantidade de votos por caso."""
    if len(df) == 0:
        return df.copy()

    out = df.copy()
    group_cols = ["emp", "no_doc", "data_lancto"]
    present_flags = [col for col in FLAG_COLUMNS if col in out.columns]
    case_votes = (
        out.groupby(group_cols, dropna=False)[present_flags].max().sum(axis=1).rename("__case_model_votes").reset_index()
        if present_flags
        else pd.DataFrame(columns=group_cols + ["__case_model_votes"])
    )
    out = out.merge(case_votes, on=group_cols, how="left")
    out["__case_model_votes"] = pd.to_numeric(out["__case_model_votes"], errors="coerce").fillna(0)
    out["__id_sort"] = out["id"].astype(str)
    out = out.sort_values(
        by=["__case_model_votes", "data_lancto", "__id_sort"],
        ascending=[False, True, True],
        kind="stable",
    )
    return out.drop(columns=["__case_model_votes", "__id_sort"], errors="ignore").reset_index(drop=True)


def _save_analysis_csv_brl(df: pd.DataFrame, path: Path) -> None:
    """Salva o consolidado em CSV com datas e números no padrão brasileiro."""
    out = df.copy()
    out["data_lancto"] = pd.to_datetime(out["data_lancto"], errors="coerce").dt.strftime("%d/%m/%Y")

    integer_cols = [col for col in FLAG_COLUMNS + ["signal"] if col in out.columns]
    for col in integer_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64")

    textual_cols = {"id", "emp", "no_doc", "tipo_doc", "destino", "area_depto", "data_lancto"}
    float_cols = [col for col in out.columns if col not in textual_cols and col not in integer_cols]
    high_precision_cols = {col for col in out.columns if col.startswith("atipico_degree_") or col.endswith("_pct")}
    for col in float_cols:
        decimals = 6 if col in high_precision_cols else 2
        out[col] = _format_brl_series_fixed(out[col], decimals=decimals)

    out.to_csv(path, sep=";", encoding="utf-8", index=False)


def _format_brl_series_fixed(series: pd.Series, decimals: int = 2) -> pd.Series:
    """Formata uma série numérica no padrão BR com precisão configurável, de forma vetorizada."""
    dec = max(int(decimals), 0)
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(arr.shape, "", dtype=object)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return pd.Series(out, index=series.index, dtype=object)
    vals = arr[finite_mask]
    factor = 10 ** dec
    scaled = np.rint(np.abs(vals) * factor).astype(np.int64)
    int_part = scaled // factor
    dec_part = scaled % factor
    int_str = pd.Series(int_part, dtype="int64").astype(str).str.replace(r"(?<=\d)(?=(\d{3})+$)", ".", regex=True)
    dec_str = pd.Series(dec_part, dtype="int64").astype(str).str.zfill(dec) if dec > 0 else pd.Series([""] * len(int_part))
    sign_str = pd.Series(np.where((vals < 0.0) & (scaled != 0), "-", ""), dtype=object)
    formatted = (sign_str + int_str + ("," + dec_str if dec > 0 else "")).to_numpy(dtype=object)
    out[np.flatnonzero(finite_mask)] = formatted
    return pd.Series(out, index=series.index, dtype=object)


def _format_brl_number(value: Any, decimals: int = 2) -> str:
    """Formata número no padrão brasileiro com precisão configurável."""
    if pd.isna(value):
        return ""
    num = float(value)
    dec = max(int(decimals), 0)
    us = f"{num:,.{dec}f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")
def sorted_models_by_source_file(models: Iterable[ModelSpec]) -> list[ModelSpec]:
    """Ordena os modelos pelo nome do arquivo-fonte."""
    return sorted(models, key=lambda m: m.source_file)


def _parse_args() -> argparse.Namespace:
    """Interpreta os argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description=(
            "Resume cobertura de atipicidade por modelo e gera output/analyze_ia_[periodo].csv "
            "com registros de no_doc com voto atipico em >= k modelos."
        )
    )
    parser.add_argument(
        "--k",
        type=int,
        default=MIN_MODELS_FOR_ANALYZE_IA,
        help=f"Limiar minimo de modelos para exportar no analyze_ia CSV (padrao: {MIN_MODELS_FOR_ANALYZE_IA}).",
    )
    parser.add_argument(
        "--only-prints",
        action="store_true",
        default=False,
        help="Exibe apenas os prints sem salvar arquivos.",
    )
    parser.add_argument(
        "--phi",
        type=float,
        default=0.25,
        help="Fator de conversao P(E|A) para ScoreR por no_doc (padrao: 0.25).",
    )
    return parser.parse_args()


def _clamp01(value: float) -> float:
    """Limita um valor numerico ao intervalo fechado entre 0 e 1."""
    return min(1.0, max(0.0, float(value)))


def _compute_model_wi_scores(
    *,
    models: list[ModelSpec],
    fully_atypical_by_model: dict[str, pd.Series],
    coverage_by_model: pd.Series,
    total_unique_no_doc: int,
) -> dict[str, float]:
    """Calcula o score Wi de cada modelo com base na cobertura cumulativa por no_doc."""
    if total_unique_no_doc <= 0:
        return {m.model_name: 0.0 for m in models}

    pct_k2 = float((coverage_by_model >= 2).sum()) / float(total_unique_no_doc)
    wi: dict[str, float] = {}
    for spec in models:
        model_series = fully_atypical_by_model.get(spec.model_name)
        model_alert_rate = float(model_series.sum()) / float(total_unique_no_doc) if model_series is not None else 0.0
        if model_alert_rate <= 1e-12:
            wi[spec.model_name] = 0.0
        else:
            wi[spec.model_name] = min(1.0, pct_k2 / model_alert_rate)
    return wi


def _compute_score_r_by_no_doc(
    *,
    model_wi: dict[str, float],
    fully_atypical_by_model: dict[str, pd.Series],
    phi: float,
) -> dict[str, float]:
    """Calcula o score_r de cada no_doc combinando os votos dos modelos e o fator phi."""
    phi = _clamp01(phi)
    score_r: dict[str, float] = {}
    if not fully_atypical_by_model:
        return score_r

    doc_index = next(iter(fully_atypical_by_model.values())).index
    for no_doc in doc_index:
        product_p_err = 1.0
        has_voter = False
        for model_name, model_series in fully_atypical_by_model.items():
            if bool(model_series.get(no_doc, False)):
                has_voter = True
                wi = _clamp01(model_wi.get(model_name, 0.0))
                p_err = 1.0 - wi
                product_p_err *= p_err

        if not has_voter:
            score_r[str(no_doc).strip()] = 0.0
            continue

        score_r_val = (1.0 - product_p_err) * phi
        score_r[str(no_doc).strip()] = _clamp01(score_r_val)

    return score_r


if __name__ == "__main__":
    main()

