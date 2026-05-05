"""Página ETL — Extrair (SAP FBL1N), Transformar (parquet) e Gerar Features."""
from __future__ import annotations

from nicegui import ui

from argos._runner import launch_job
from argos.layout import build_layout

_run_script = launch_job


@ui.page("/etl")
def etl_page():
    build_layout(page_title="ETL")
    with ui.column().classes("w-full q-pa-lg gap-md"):
        ui.label("ETL — Extração e Transformação").classes("text-h5 text-weight-bold")
        ui.separator()

        # ── Extrair ──────────────────────────────────────────────────────────
        with ui.expansion("Extrair — SAP FBL1N", icon="storage", value=True).classes("w-full"):
            ui.markdown("Conecta ao SAP GUI Scripting e exporta o relatório FBL1N para parquet.")
            ui.button(
                "Executar extração SAP",
                on_click=lambda: _run_script("ingestion.py", "ETL", "extrair", "Ingestão SAP FBL1N"),
            ).props("color=primary")

        # ── BP ───────────────────────────────────────────────────────────────
        with ui.expansion("Parceiros BP", icon="group", value=False).classes("w-full"):
            ui.markdown("Atualiza a base de parceiros de negócio a partir do SAP.")
            ui.button(
                "Executar atualização BP",
                on_click=lambda: _run_script("base_bp.py", "ETL", "bp", "Base BP"),
            ).props("color=primary")

        # ── Features ─────────────────────────────────────────────────────────
        with ui.expansion("Gerar Features", icon="settings", value=False).classes("w-full"):
            ui.markdown("Executa o pipeline de feature engineering sobre os dados brutos.")
            ui.button(
                "Gerar features",
                on_click=lambda: _run_script("features.py", "ETL", "features", "Feature Engineering"),
            ).props("color=primary")
