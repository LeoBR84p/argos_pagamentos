"""Aba ETL: ingestion, base_users, base_bp, features, com validacao pos-execucao."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from dashboard.components.history_table import render_history_expander  # noqa: E402
from dashboard.components.control_tower import render_stage_side_panel  # noqa: E402
from dashboard.components.log_viewer import render_etl_validation_card  # noqa: E402
from dashboard.components.step_helpers import (  # noqa: E402
    EXECUTED_FILE,
    check_sap_gui_available,
    render_step_buttons,
)
from dashboard.orchestrator import run_step_sequence  # noqa: E402
from dashboard.prerequisites import check_prerequisites  # noqa: E402


def render_etl_tab(st: Any, state: dict[str, Any]) -> None:
    """Renderiza aba ETL com botoes de execucao das etapas principais e validacao pos-execucao."""
    st.markdown(
        """
        <div class="argos-tab-hero tab-etl">
          <span class="hero-icon"></span>
          <div>
            <p class="hero-title">ETL</p>
            <p class="hero-sub">Ingestao, bases auxiliares e features</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([2.45, 1.15])

    with left:
        st.markdown(
            '<div class="argos-section-title sec-etl"><span class="section-icon"></span>PIPELINE ETL</div>',
            unsafe_allow_html=True,
        )
        sap_ok = check_sap_gui_available()
        if sap_ok:
            st.success("SAP GUI detectado.")
        else:
            st.warning("SAP GUI nao detectado. A etapa ingestion pode falhar.")

        etl_steps: list[tuple[str, str, str]] = [
            ("Rodar ingestion.py", "ingestion.py", "1/4 - ingestion"),
            ("Rodar base_users.py", "base_users.py", "2/4 - base_users"),
            ("Rodar base_bp.py", "base_bp.py", "3/4 - base_bp"),
            ("Rodar features.py", "features.py", "4/4 - features"),
        ]
        st.markdown('<div class="argos-section-title sec-etl"><span class="section-icon"></span>ETAPAS DE EXECUCAO</div>', unsafe_allow_html=True)
        render_step_buttons(st, stage_key="etl", state=state, steps=etl_steps)

        full_ok = all(check_prerequisites(s[1])[0] for s in etl_steps)
        if st.button("Executar ETL completo", key="etl_full", disabled=not full_ok):
            run_step_sequence(
                stage_key="etl",
                steps=[(s[1], s[2]) for s in etl_steps],
                executed_file=EXECUTED_FILE,
                st=st,
            )

        st.markdown('<div class="argos-section-title sec-etl"><span class="section-icon"></span>VALIDACAO POS-ETL</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        with cols[0]:
            for step in etl_steps[:2]:
                render_etl_validation_card(st, step[1])
        with cols[1]:
            for step in etl_steps[2:]:
                render_etl_validation_card(st, step[1])

        render_history_expander(st, "etl", scripts=[s[1] for s in etl_steps])

    with right:
        render_stage_side_panel(st, state, stage_key="etl", key_suffix="etl")
