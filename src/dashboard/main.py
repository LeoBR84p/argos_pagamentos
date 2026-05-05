"""Argos Dashboard â€” entrypoint Streamlit.

Inicializa o painel de orquestracao com 5 abas (Setup, ETL, Treinamento, Drift,
Pontuacao). A logica e distribuida nos modulos:
- ``state.py``: leitura/escrita de log/dashboard_state.json
- ``orchestrator.py``: subprocess.Popen, streaming, paralelismo, cancelamento
- ``prerequisites.py``: verificacao de artefatos por script
- ``config_editor.py``: edicao auditavel de src/config.py
- ``components/``: status_bar, history_table, log_viewer, proxy_modal, step_helpers
- ``pages/``: setup_page, etl_page, training_page, drift_page, scoring_page

Re-exporta um conjunto de funcoes/constantes para retrocompatibilidade com testes
existentes (tests/test_dashboard.py).
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[1]
PROJ_ROOT = SRC_LOCAL.parent

# Garante que ``src`` precede a raiz do projeto no sys.path. Isso evita que
# ``import dashboard`` resolva para ``<root>/dashboard.py`` (launcher Streamlit)
# em vez do pacote ``src/dashboard/``.
_src_str = str(SRC_LOCAL)
_root_str = str(PROJ_ROOT)
sys.path[:] = [p for p in sys.path if p != _src_str]
sys.path.insert(0, _src_str)

# Remove qualquer import previo de ``dashboard`` que tenha resolvido para o
# modulo simples (launcher), forcando re-resolucao para o pacote.
_existing = sys.modules.get("dashboard")
if _existing is not None and not hasattr(_existing, "__path__"):
    for _name in [m for m in list(sys.modules) if m == "dashboard" or m.startswith("dashboard.")]:
        del sys.modules[_name]

from paths import GENERAL_LOG_PATH  # noqa: E402,F401  (re-export para testes)

from dashboard.components.control_tower import (  # noqa: E402
    render_footer,
    render_main_header,
    render_workflow_row,
)
from dashboard.config_editor import (  # noqa: E402
    apply_config_updates,
    python_literal,
    save_config_updates,
)
from dashboard.pages.drift_page import render_drift_tab  # noqa: E402
from dashboard.pages.etl_page import render_etl_tab  # noqa: E402
from dashboard.pages.scoring_page import render_scoring_tab  # noqa: E402
from dashboard.pages.setup_page import render_setup_tab  # noqa: E402
from dashboard.pages.training_page import render_training_tab  # noqa: E402
from dashboard.components.history_table import read_pipeline_log  # noqa: E402
from dashboard.prerequisites import check_prerequisites  # noqa: E402
from dashboard.state import load_dashboard_state  # noqa: E402

# Aliases retrocompativeis com testes/imports antigos.
_check_prerequisites = check_prerequisites


def _read_pipeline_log(scripts: list[str], limit: int = 10) -> list[dict[str, Any]]:
    """Wrapper retrocompativel: usa GENERAL_LOG_PATH desta modulo (monkeypatchavel)."""
    return read_pipeline_log(scripts=scripts, limit=limit, log_path=GENERAL_LOG_PATH)


def _last_durations_by_script() -> dict[str, float]:
    """Wrapper retrocompativel: le GENERAL_LOG_PATH desta modulo (monkeypatchavel)."""
    import json
    import re

    if not GENERAL_LOG_PATH.exists():
        return {}
    out: dict[str, float] = {}
    pat = re.compile(r"duracao_s=([0-9]+\.?[0-9]*)")
    tokens = (
        "_isoforest", "_lof", "_hbos", "_copod", "_ecod", "_eif",
        "_fastabod", "_gmm", "_knn", "_kdeadaptive", "_mcd", "_iqr",
        "_benfordregression", "_benford", "_autoencoder", "_tcnautoencoder",
    )
    try:
        for line in GENERAL_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # linha corrompida no JSONL: pula sem barrar a leitura das demais
                continue
            etapa = str(rec.get("etapa", ""))
            res = str(rec.get("resultado", ""))
            m = pat.search(res)
            if not m:
                continue
            for token in tokens:
                if token in etapa:
                    out[token.lstrip("_")] = float(m.group(1))
                    break
    except OSError as exc:
        # Falha de IO ao ler o JSONL: registra causa e devolve o que coletou.
        import logging
        logging.getLogger("dashboard.main").warning(
            "_last_durations_by_script: leitura de %s falhou: %s",
            GENERAL_LOG_PATH,
            exc,
        )
        return out
    return out


def main() -> None:
    """Inicializa o dashboard Argos e renderiza as abas operacionais do pipeline."""
    st = importlib.import_module("streamlit")

    st.set_page_config(
        page_title="Argos",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _apply_theme(st)
    state = load_dashboard_state()
    render_main_header(st, state)
    render_workflow_row(st, state)

    st.markdown('<div class="argos-tabs-shell">', unsafe_allow_html=True)
    st.markdown("### AREAS OPERACIONAIS")

    tabs = st.tabs(["Setup", "ETL", "Treinamento", "Drift", "Pontuacao"])
    with tabs[0]:
        render_setup_tab(st, state)
    with tabs[1]:
        render_etl_tab(st, state)
    with tabs[2]:
        render_training_tab(st, state)
    with tabs[3]:
        render_drift_tab(st, state)
    with tabs[4]:
        render_scoring_tab(st, state)

    st.markdown("</div>", unsafe_allow_html=True)
    render_footer(st)


def _apply_theme(st: Any) -> None:
    """Aplica tema dark de torre de controle com destaque em teal e ciano.

    O CSS e mantido em ``src/dashboard/assets/theme.css`` para separar a
    configuracao visual do codigo Python. O arquivo e lido a cada chamada
    (Streamlit re-roda o script inteiro a cada interacao, portanto cache em
    modulo nao traz beneficio) e injetado via ``st.markdown`` com
    ``unsafe_allow_html=True``.

    Em caso de ausencia ou falha de leitura, o tema padrao do Streamlit e
    mantido e a causa e registrada no logger geral.
    """
    css_path = Path(__file__).resolve().parent / "assets" / "theme.css"
    try:
        css = css_path.read_text(encoding="utf-8")
    except OSError as exc:
        import logging
        logging.getLogger("dashboard.main").warning(
            "_apply_theme: nao foi possivel ler %s: %s", css_path, exc
        )
        return
    st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)


__all__ = [
    "main",
    "apply_config_updates",
    "python_literal",
    "save_config_updates",
    "check_prerequisites",
    "read_pipeline_log",
    "load_dashboard_state",
    "GENERAL_LOG_PATH",
    "_check_prerequisites",
    "_read_pipeline_log",
    "_last_durations_by_script",
]


if __name__ == "__main__":
    main()
