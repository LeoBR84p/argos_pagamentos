"""Página Score — Geração de scores e verificação de erros."""
from __future__ import annotations

from nicegui import ui

from argos._runner import launch_job
from argos.layout import build_layout

_run_script = launch_job


@ui.page("/score")
def score_page():
    build_layout(page_title="Score")
    with ui.column().classes("w-full q-pa-lg gap-md"):
        ui.label("Score — Detecção de Situações Atípicas").classes("text-h5 text-weight-bold")
        ui.separator()

        with ui.expansion("Configurar Embedding", icon="link", value=True).classes("w-full"):
            ui.markdown("Define parâmetros e aplica embedding aos dados de score.")
            ui.button(
                "Configurar embedding",
                on_click=lambda: _run_script("set_embedding.py", "Score", "config", "Set Embedding"),
            ).props("color=primary")

        with ui.expansion("Gerar Score", icon="track_changes", value=False).classes("w-full"):
            ui.markdown("Executa os modelos nos dados de score e gera outputs de situações atípicas.")
            ui.button(
                "Gerar score (analyze_ia)",
                on_click=lambda: _run_script("analyze_ia.py", "Score", "score", "Analyze IA"),
            ).props("color=primary")

        with ui.expansion("Verificar Resultado", icon="check_circle", value=False).classes("w-full"):
            ui.markdown("Lê saídas dos modelos e computa métricas ensemble.")
            ui.button(
                "Ler resultados (outcome_reader)",
                on_click=lambda: _run_script("outcome_reader.py", "Score", "verificar", "Outcome Reader"),
            ).props("color=primary")
