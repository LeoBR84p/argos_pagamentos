"""Main NiceGUI app — registra páginas e inicia servidor na porta 8080."""
from __future__ import annotations

from nicegui import app, ui


def _suppress_js_timeout(e: Exception) -> None:
    """Suprime TimeoutError de chamadas JavaScript antes do browser conectar.

    O NiceGUI dispara _request_value nos drawers e callbacks de timer antes
    de o WebSocket estar estabelecido, gerando TimeoutError inofensivo que
    polui o terminal. Demais exceções são relançadas normalmente.
    """
    if not isinstance(e, TimeoutError):
        raise e


app.on_exception(_suppress_js_timeout)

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
