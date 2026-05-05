"""Página Análise — Visualização de anomalias e histórico."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from nicegui import ui

from argos.layout import build_layout

_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "data" / "output"


def _load_latest_output() -> pd.DataFrame:
    if not _OUTPUT_DIR.exists():
        return pd.DataFrame()
    parquets = sorted(_OUTPUT_DIR.glob("*.parquet"), reverse=True)
    if not parquets:
        return pd.DataFrame()
    try:
        return pd.read_parquet(parquets[0])
    except Exception:
        return pd.DataFrame()


@ui.page("/analise")
def analyse_page():
    build_layout(page_title="Análise")
    with ui.column().classes("w-full q-pa-lg gap-md"):
        ui.label("Análise — Situações Atípicas Detectadas").classes("text-h5 text-weight-bold")
        ui.separator()

        with ui.expansion("Listar Situações Atípicas", icon="search", value=True).classes("w-full"):
            df = _load_latest_output()
            if df.empty:
                ui.label("Nenhum resultado encontrado em data/output/").classes("text-caption text-grey")
            else:
                # mostra top 100 linhas com maior score de situação atípica
                score_col = next((c for c in df.columns if "atipico" in c.lower() or "score" in c.lower()), None)
                if score_col:
                    df = df.sort_values(score_col, ascending=False)
                display_cols = [c for c in ["no_doc", "data_lancto", "mont_mi", "destino", score_col] if c and c in df.columns]
                sample = df[display_cols].head(100)
                ui.label(f"Exibindo {len(sample)} de {len(df)} registros (arquivo mais recente)").classes("text-caption")
                ui.table(
                    columns=[{"name": c, "label": c, "field": c, "sortable": True} for c in display_cols],
                    rows=sample.fillna("").astype(str).to_dict(orient="records"),
                ).classes("w-full")

        with ui.expansion("Ver Histórico", icon="history", value=False).classes("w-full"):
            if not _OUTPUT_DIR.exists():
                ui.label("Diretório data/output/ não encontrado.").classes("text-caption text-grey")
            else:
                parquets = sorted(_OUTPUT_DIR.glob("*.parquet"), reverse=True)
                if not parquets:
                    ui.label("Nenhum arquivo de saída encontrado.").classes("text-caption text-grey")
                else:
                    ui.label(f"{len(parquets)} arquivo(s) disponível(is):").classes("text-caption")
                    for p in parquets[:20]:
                        ui.label(f"• {p.name}").classes("text-caption text-mono")
