"""Aba Setup: parametros SAP e modelo."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from config import C_REAL, MIN_MODELS_FOR_ANALYZE_IA, VARIANTE  # noqa: E402

from dashboard.components.control_tower import (  # noqa: E402
    render_radar_panel,
    render_recent_events_panel,
)
from dashboard.components.history_table import render_history_expander  # noqa: E402
from dashboard.components.step_helpers import render_contamination_inputs  # noqa: E402
from dashboard.config_editor import save_config_updates  # noqa: E402

EXECUTED_FILE = str(SRC_LOCAL / "dashboard" / "main.py")


def render_setup_tab(st: Any, state: dict[str, Any] | None = None) -> None:
    """Renderiza aba Setup em formato torre de controle com radar e eventos."""
    state = state or {}

    st.markdown(
        """
        <div class="argos-tab-hero tab-setup">
          <span class="hero-icon"></span>
          <div>
            <p class="hero-title">SETUP</p>
            <p class="hero-sub">Parametros de controle e calibracao</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, center, right = st.columns([1.2, 2.5, 1.2])

    with left:
        critical_alerts = _critical_stages_count(state)
        render_radar_panel(
            st,
            variante=str(VARIANTE),
            total_models=12,
            critical_alerts=critical_alerts,
        )

    with center:
        st.markdown('<div class="argos-section-title sec-setup"><span class="section-icon"></span>CONFIGURACAO ATIVA</div>', unsafe_allow_html=True)
        c1, c2, c4 = st.columns(3)
        variante = c1.text_input("Variante SAP", value=str(VARIANTE))
        min_models = c2.number_input(
            "Min modelos IA",
            min_value=1,
            max_value=30,
            value=int(MIN_MODELS_FOR_ANALYZE_IA),
            step=1,
        )
        c_real = c4.number_input(
            "Taxa confirmados C_REAL",
            min_value=0.0,
            max_value=1.0,
            value=float(C_REAL),
            step=0.01,
        )

        st.markdown('<div class="argos-section-title sec-setup"><span class="section-icon"></span>CONTAMINATION POR MODELO</div>', unsafe_allow_html=True)
        contamination = render_contamination_inputs(st)

        updates: dict[str, Any] = {
            "VARIANTE": variante.strip(),
            "MIN_MODELS_FOR_ANALYZE_IA": int(min_models),
            "C_REAL": float(c_real),
        }
        updates.update(contamination)

        if st.button("Salvar configuracao", key="save_config"):
            backup_path = save_config_updates(updates, executed_file=EXECUTED_FILE)
            if backup_path is None:
                st.info("Nenhuma alteracao detectada. Configuracao sem mudancas.")
            else:
                st.success(f"Configuracao salva. Backup: {backup_path.name}")

    with right:
        render_recent_events_panel(st, state, key_suffix="setup")

    render_history_expander(
        st,
        "setup",
        scripts=["main.py", "set_embedding.py", "set_contamination.py"],
    )


def _critical_stages_count(state: dict[str, Any]) -> int:
    """Conta quantas macroetapas estao em estado de erro para indicador de radar."""
    total = 0
    for key in ["setup", "etl", "treinamento", "drift", "pontuacao"]:
        stage = state.get(key, {})
        if str(stage.get("status", "")) == "erro":
            total += 1
    return total
