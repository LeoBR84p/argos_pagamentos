from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import importlib
import pandas as pd

from dashboard2.bedrock_client import query_dashboard_ia
from dashboard2.build_db import ensure_dashboard_db
from paths import LOG_DIR


logger = logging.getLogger("dashboard2")


def main() -> None:
    """Entrada manual para validar geração da base analítica."""
    db_path, manifest = ensure_dashboard_db(force_rebuild=False)
    print(db_path)
    print(manifest.get("updated_at", ""))


def connect_dashboard_db(force_rebuild: bool = False) -> tuple[Any, Path, dict[str, Any]]:
    """Gera base analítica quando necessário e retorna conexão DuckDB read-only."""
    duckdb = importlib.import_module("duckdb")
    db_path, manifest = ensure_dashboard_db(force_rebuild=force_rebuild)
    conn = duckdb.connect(str(db_path), read_only=True)
    return conn, db_path, manifest


def run_query(conn: Any, query: str) -> pd.DataFrame:
    """Executa query no DuckDB com fallback para DataFrame vazio."""
    try:
        return conn.execute(query).fetchdf()
    except Exception as exc:
        logger.warning("Query falhou: %s", exc, exc_info=True)
        return pd.DataFrame()


def run_query_params(conn: Any, query: str, params: list[Any]) -> pd.DataFrame:
    """Executa query parametrizada no DuckDB com fallback para DataFrame vazio."""
    try:
        return conn.execute(query, params).fetchdf()
    except Exception as exc:
        logger.warning("Query parametrizada falhou: %s", exc, exc_info=True)
        return pd.DataFrame()


def table_columns(conn: Any, table_name: str) -> set[str]:
    """Retorna conjunto de colunas existentes na tabela, com fallback vazio."""
    try:
        rows = conn.execute(f"PRAGMA table_info('{table_name}')").fetchall()
    except Exception as exc:
        logger.warning("Falha ao inspecionar colunas de %s: %s", table_name, exc, exc_info=True)
        return set()
    return {str(row[1]) for row in rows}


def ensemble_risk_expr(conn: Any, alias: str = "") -> str:
    """Retorna expressão SQL para score de risco em pct com fallback por schema."""
    cols = table_columns(conn, "fact_ensemble")
    prefix = f"{alias}." if alias else ""
    if "score_r_pct" in cols:
        return f"COALESCE({prefix}score_r_pct,0)"
    if "signal" in cols:
        return f"COALESCE({prefix}signal,0) * 100.0"
    return "0.0"


def ensemble_consensus_count_expr(conn: Any, alias: str = "") -> str:
    """Retorna coluna de consenso disponível para contagem mínima de sinalização."""
    cols = table_columns(conn, "fact_ensemble")
    prefix = f"{alias}." if alias else ""
    if "n_modelos_sinalizado" in cols:
        return f"COALESCE({prefix}n_modelos_sinalizado,0)"
    if "n_grupos_sinalizado" in cols:
        return f"COALESCE({prefix}n_grupos_sinalizado,0)"
    return "0"


def parse_embedding_distances(df: pd.DataFrame) -> pd.DataFrame:
    """Converte embedding_context_json em distâncias padronizadas por eixo."""
    cols = [
        "no_doc",
        "area_depto",
        "destino",
        "area_depto_ik",
        "area_depto_autoencoder",
        "area_depto_tcnautoencoder",
        "destino_ik",
        "destino_autoencoder",
        "destino_tcnautoencoder",
    ]
    if df.empty or "embedding_context_json" not in df.columns:
        return pd.DataFrame(columns=cols)

    out_rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        raw = str(row.get("embedding_context_json", "") or "").strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except Exception:
            continue

        rec: dict[str, Any] = {
            "no_doc": row.get("no_doc", ""),
            "area_depto": row.get("area_depto", row.get("unidade", "")),
            "destino": row.get("destino", ""),
        }
        axes = [
            ("area_depto", "ik"),
            ("area_depto", "autoencoder"),
            ("area_depto", "tcnautoencoder"),
            ("destino", "ik"),
            ("destino", "autoencoder"),
            ("destino", "tcnautoencoder"),
        ]
        for top, model in axes:
            key = f"{top}_{model}"
            val = payload.get(top, {}).get(model, {}).get("embedding_distance")
            try:
                rec[key] = float(val)
            except (TypeError, ValueError):
                rec[key] = 0.0
        out_rows.append(rec)

    if not out_rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(out_rows)
    for col in cols:
        if col not in out.columns:
            out[col] = 0.0 if col.endswith(("_ik", "_autoencoder", "_tcnautoencoder")) else ""
    return out[cols]


def render_component_ia_panel(
    *,
    st: Any,
    conn: Any,
    available_components: dict[str, dict[str, Any]],
    tab_id: str = "",
    key_suffix: str = "",
) -> None:
    """Renderiza bloco de consulta IA com seleção de componentes de referência."""
    component_ids = list(available_components.keys())
    if not component_ids:
        return

    st.markdown("#### ia_consulta")
    selected = st.multiselect(
        "Selecionar componentes de referência para contexto IA",
        options=component_ids,
        default=component_ids[:1],
        key=f"ia_components_{key_suffix}",
    )

    ctx: dict[str, Any] = {"tab_id": tab_id, "selected_components": selected}
    for cid in selected:
        comp_ctx = dict(available_components.get(cid, {}))
        comp_df = run_query_params(
            conn,
            """
            SELECT component_id, tab_id, description, calculation, analysis_guide
            FROM ref_component_context
            WHERE component_id = ?
            LIMIT 1
            """,
            [cid],
        )
        if not comp_df.empty:
            row = comp_df.iloc[0]
            comp_ctx["description"] = str(row.get("description", ""))
            comp_ctx["calculation"] = str(row.get("calculation", ""))
            comp_ctx["analysis_guide"] = str(row.get("analysis_guide", ""))
        ctx[cid] = comp_ctx

    area_key = f"ia_question_{key_suffix}"
    btn_key = f"ia_button_{key_suffix}"
    out_key = f"ia_answer_{key_suffix}"
    question = st.text_area("Pergunta ad-hoc para IA", key=area_key)
    if st.button("Consultar IA", key=btn_key) and question.strip():
        answer = query_dashboard_ia(question.strip(), context=ctx)
        st.session_state[out_key] = answer
        payload = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "tab_id": tab_id,
            "selected_components": selected,
            "question": question.strip(),
            "context_sent": ctx,
            "response": answer,
        }
        path = LOG_DIR / "dashboard_ia_queries.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        st.success("Consulta IA registrada.")

    if out_key in st.session_state:
        st.text_area("Resposta IA", value=str(st.session_state[out_key]), height=180, key=f"ia_answer_box_{key_suffix}")


def format_brl(value: Any) -> str:
    """Formata número no padrão brasileiro com separador de milhar."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return ""
    us = f"{num:,.2f}"
    return us.replace(",", "_").replace(".", ",").replace("_", ".")


if __name__ == "__main__":
    main()
