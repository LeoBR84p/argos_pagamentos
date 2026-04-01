from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import importlib
import pandas as pd

from dashboard2.build_db import ensure_dashboard_db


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
