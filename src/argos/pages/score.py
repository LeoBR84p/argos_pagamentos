"""Página Score — Geração de scores e verificação de erros."""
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


@ui.page("/score")
def score_page():
    build_layout(page_title="Score")
    with ui.column().classes("w-full q-pa-lg gap-md"):
        ui.label("Score — Detecção de Anomalias").classes("text-h5 text-weight-bold")
        ui.separator()

        with ui.expansion("🔗 Configurar Embedding", value=True).classes("w-full"):
            ui.markdown("Define parâmetros e aplica embedding aos dados de score.")
            ui.button(
                "Configurar embedding",
                on_click=lambda: _run_script("set_embedding.py", "Score", "config", "Set Embedding"),
            ).props("color=primary")

        with ui.expansion("🎯 Gerar Score", value=False).classes("w-full"):
            ui.markdown("Executa os modelos nos dados de score e gera outputs de anomalia.")
            ui.button(
                "Gerar score (analyze_ia)",
                on_click=lambda: _run_script("analyze_ia.py", "Score", "score", "Analyze IA"),
            ).props("color=primary")

        with ui.expansion("✅ Verificar Resultado", value=False).classes("w-full"):
            ui.markdown("Lê saídas dos modelos e computa métricas ensemble.")
            ui.button(
                "Ler resultados (outcome_reader)",
                on_click=lambda: _run_script("outcome_reader.py", "Score", "verificar", "Outcome Reader"),
            ).props("color=primary")
