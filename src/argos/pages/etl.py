"""Página ETL — Extrair (SAP FBL1N), Transformar (parquet) e Gerar Features."""
from __future__ import annotations

import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

from nicegui import ui

from argos.layout import build_layout
from argos.jobs import JobRecord, register_job

_SRC = Path(__file__).resolve().parents[2]


def _run_script(script: str, phase: str, step: str, name: str) -> None:
    rec = JobRecord(
        job_id=str(uuid.uuid4()),
        pid=0,
        name=name,
        phase=phase,
        step=step,
        status="running",
        started_at=datetime.now().isoformat(timespec="seconds"),
    )
    proc = subprocess.Popen(
        [sys.executable, str(_SRC / script)],
        cwd=str(_SRC.parent),
    )
    rec.pid = proc.pid
    register_job(rec)
    ui.notify(f"Job iniciado: {name} (pid={proc.pid})", type="positive")


@ui.page("/etl")
def etl_page():
    build_layout(page_title="ETL")
    with ui.column().classes("w-full q-pa-lg gap-md"):
        ui.label("ETL — Extração e Transformação").classes("text-h5 text-weight-bold")
        ui.separator()

        # ── Extrair ──────────────────────────────────────────────────────────
        with ui.expansion("🗄️ Extrair — SAP FBL1N", value=True).classes("w-full"):
            ui.markdown("Conecta ao SAP GUI Scripting e exporta o relatório FBL1N para parquet.")
            ui.button(
                "Executar extração SAP",
                on_click=lambda: _run_script("ingestion.py", "ETL", "extrair", "Ingestão SAP FBL1N"),
            ).props("color=primary")

        # ── BP ───────────────────────────────────────────────────────────────
        with ui.expansion("👥 Parceiros BP", value=False).classes("w-full"):
            ui.markdown("Atualiza a base de parceiros de negócio a partir do SAP.")
            ui.button(
                "Executar atualização BP",
                on_click=lambda: _run_script("base_bp.py", "ETL", "bp", "Base BP"),
            ).props("color=primary")

        # ── Features ─────────────────────────────────────────────────────────
        with ui.expansion("⚙️ Gerar Features", value=False).classes("w-full"):
            ui.markdown("Executa o pipeline de feature engineering sobre os dados brutos.")
            ui.button(
                "Gerar features",
                on_click=lambda: _run_script("features.py", "ETL", "features", "Feature Engineering"),
            ).props("color=primary")
