"""Main NiceGUI app — registra páginas e inicia servidor na porta 8080."""
from __future__ import annotations

from nicegui import ui

# importa todas as páginas para registrar os @ui.page decorators
import argos.pages.home  # noqa: F401
import argos.pages.etl  # noqa: F401
import argos.pages.train  # noqa: F401
import argos.pages.score  # noqa: F401
import argos.pages.analyse  # noqa: F401
import argos.pages.jobs  # noqa: F401


def run() -> None:
    ui.run(
        port=8080,
        title="Argos — Pagamentos",
        dark=True,
        reload=False,
        show=True,
        favicon="🔍",
    )
