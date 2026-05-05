"""Helpers compartilhados pelas paginas (botoes de etapa, contamination, datas)."""

from __future__ import annotations

import importlib
import random
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from config import (  # noqa: E402
    BENFORDREGRESSION_CONTAMINATION,
    COPOD_CONTAMINATION,
    ECOD_CONTAMINATION,
    EIF_CONTAMINATION,
    FABOD_CONTAMINATION,
    GMM_CONTAMINATION,
    HBOS_CONTAMINATION,
    ISOFOR_CONTAMINATION,
    KDEADAPTIVE_CONTAMINATION,
    KNN_CONTAMINATION,
    LOF_CONTAMINATION,
    MCD_CONTAMINATION,
)

from dashboard.orchestrator import run_pipeline_step  # noqa: E402
from dashboard.prerequisites import check_prerequisites  # noqa: E402

EXECUTED_FILE = str(SRC_LOCAL / "dashboard" / "main.py")


def to_date(iso_text: str) -> date:
    """Converte data ISO para objeto date com fallback para data atual."""
    try:
        return datetime.strptime(iso_text, "%Y-%m-%d").date()
    except Exception:
        return datetime.now().date()


def check_sap_gui_available() -> bool:
    """Verifica disponibilidade do SAP GUI por COM quando executando no Windows."""
    try:
        win32_client = importlib.import_module("win32com.client")
        _ = win32_client.GetObject("SAPGUI")
        return True
    except Exception:
        return False


def render_step_buttons(
    st: Any,
    stage_key: str,
    state: dict[str, Any],
    steps: list[tuple[str, str, str]],
) -> None:
    """Renderiza botoes para uma lista de scripts da etapa, desabilitando quando faltam pre-requisitos."""
    _ = state
    cols = st.columns(len(steps))
    for idx, (label, script_rel, etapa) in enumerate(steps):
        ok_pre, missing = check_prerequisites(script_rel)
        with cols[idx]:
            disabled = not ok_pre
            clicked = st.button(
                label,
                key=f"btn_{stage_key}_{idx}_{script_rel}",
                disabled=disabled,
                help="Pre-requisitos: " + ", ".join(missing) if missing else None,
            )
            if disabled and missing:
                st.info("Faltando: " + ", ".join(missing))
        if clicked:
            ok, output = run_pipeline_step(
                stage_key=stage_key,
                script_rel=script_rel,
                etapa=etapa,
                executed_file=EXECUTED_FILE,
                st=st,
            )
            if ok:
                st.success(f"{label} concluido.")
            else:
                st.error(f"{label} falhou.")
                with st.expander("Saida completa"):
                    st.code(output, language="text")


def render_contamination_inputs(st: Any) -> dict[str, float]:
    """Renderiza cards de contamination por modelo e retorna dicionario atualizado."""
    defaults = {
        "ISOFOR_CONTAMINATION": float(ISOFOR_CONTAMINATION),
        "EIF_CONTAMINATION": float(EIF_CONTAMINATION),
        "KNN_CONTAMINATION": float(KNN_CONTAMINATION),
        "FABOD_CONTAMINATION": float(FABOD_CONTAMINATION),
        "MCD_CONTAMINATION": float(MCD_CONTAMINATION),
        "GMM_CONTAMINATION": float(GMM_CONTAMINATION),
        "LOF_CONTAMINATION": float(LOF_CONTAMINATION),
        "ECOD_CONTAMINATION": float(ECOD_CONTAMINATION),
        "HBOS_CONTAMINATION": float(HBOS_CONTAMINATION),
        "COPOD_CONTAMINATION": float(COPOD_CONTAMINATION),
        "BENFORDREGRESSION_CONTAMINATION": float(BENFORDREGRESSION_CONTAMINATION),
        "KDEADAPTIVE_CONTAMINATION": float(KDEADAPTIVE_CONTAMINATION),
    }
    updates: dict[str, float] = {}
    cols = st.columns(3)
    for idx, key in enumerate(defaults):
        value = defaults[key]
        sev = _severity_class(value)
        with cols[idx % 3]:
            st.markdown(
                (
                    f'<div class="argos-model-card {sev}">'
                    f"<h4>{key}</h4>"
                    f'<div class="argos-model-value {_sparkline_class(value)}">{value:.4f}</div>'
                    f"{_sparkline_svg(key=key, center=value)}"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
            updates[key] = float(
                st.number_input(
                    f"Ajuste {key}",
                    min_value=0.0,
                    max_value=0.5,
                    value=value,
                    step=0.0001,
                    format="%.4f",
                    key=f"cont_{key}",
                    label_visibility="collapsed",
                )
            )
    return updates


def _severity_class(value: float) -> str:
    """Retorna classe de severidade visual para valor de contamination."""
    if value >= 0.03:
        return "sev-critical"
    if value >= 0.012:
        return "sev-warn"
    return "sev-ok"


def _sparkline_class(value: float) -> str:
    """Retorna classe de cor para destaque numerico do card."""
    if value >= 0.03:
        return "spark-critical"
    if value >= 0.012:
        return "spark-warn"
    return "spark-ok"


def _sparkline_svg(key: str, center: float) -> str:
    """Gera sparkline SVG estatico e leve baseado no valor central por modelo."""
    rng = random.Random(key)
    values: list[float] = []
    for _ in range(18):
        jitter = rng.uniform(-0.0035, 0.0035)
        values.append(min(0.05, max(0.0, center + jitter)))

    maxv = max(values) if values else 1.0
    minv = min(values) if values else 0.0
    spread = max(maxv - minv, 0.0001)

    points: list[str] = []
    for idx, val in enumerate(values):
        x = round((idx / max(len(values) - 1, 1)) * 100, 2)
        y = round(36 - ((val - minv) / spread) * 26, 2)
        points.append(f"{x},{y}")

    return (
        '<svg viewBox="0 0 100 40" aria-hidden="true">'
        f'<polyline points="{" ".join(points)}" '
        'style="fill:none;stroke:currentColor;stroke-width:1.8;opacity:0.9" />'
        "</svg>"
    )
