"""Página Treino — Análise de variáveis, drift, treinamento e performance."""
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


@ui.page("/treino")
def train_page():
    build_layout(page_title="Treino")
    with ui.column().classes("w-full q-pa-lg gap-md"):
        ui.label("Treino — Modelos de Anomalia").classes("text-h5 text-weight-bold")
        ui.separator()

        with ui.expansion("📊 Análise de Variáveis", value=True).classes("w-full"):
            ui.markdown("Executa análise exploratória e de embedding.")
            ui.button(
                "Analisar embedding",
                on_click=lambda: _run_script("analyze_embedding.py", "Treino", "embedding", "Análise Embedding"),
            ).props("color=primary")

        with ui.expansion("🔀 Contaminação / Drift", value=False).classes("w-full"):
            ui.markdown("Configura nível de contaminação e analisa drift de distribuição.")
            with ui.row():
                ui.button(
                    "Configurar contaminação",
                    on_click=lambda: _run_script("set_contamination.py", "Treino", "contaminação", "Set Contamination"),
                ).props("color=primary")
                ui.button(
                    "Analisar contaminação",
                    on_click=lambda: _run_script("analyze_contamination.py", "Treino", "drift", "Análise Contaminação"),
                ).props("color=secondary")

        with ui.expansion("🚂 Treinar Embedding IK", value=False).classes("w-full"):
            ui.markdown("Treina o modelo de embedding IK com os dados de treino disponíveis.")
            ui.button(
                "Treinar embedding IK",
                on_click=lambda: _run_script("train_embedding_ik.py", "Treino", "fit", "Treino Embedding IK"),
            ).props("color=primary")

        with ui.expansion("📈 Performance / Benchmark", value=False).classes("w-full"):
            ui.markdown("Avalia performance e compara modelos após o treino.")
            ui.button(
                "Calcular probabilidade",
                on_click=lambda: _run_script("probability.py", "Treino", "benchmark", "Probability"),
            ).props("color=primary")
