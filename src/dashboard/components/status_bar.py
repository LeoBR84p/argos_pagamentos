"""Faixa de status superior com badges das macroetapas do pipeline."""

from __future__ import annotations

from typing import Any


def safe_ts_text(value: str) -> str:
    """Normaliza texto de timestamp para exibicao segura."""
    if not value:
        return "sem execucao"
    return value.replace("T", " ")


def render_status_badges(st: Any, state: dict[str, Any]) -> None:
    """Renderiza faixa superior de status das cinco macroetapas do workflow."""
    labels = {
        "setup": "Setup",
        "etl": "ETL",
        "treinamento": "Treinamento",
        "drift": "Drift",
        "pontuacao": "Pontuacao",
    }
    icons = {
        "nao_executado": "⬜",
        "em_execucao": "🔄",
        "concluido": "✅",
        "erro": "❌",
    }
    st.markdown('<div class="argos-status-wrap">', unsafe_allow_html=True)
    cols = st.columns(5)
    for idx, key in enumerate(["setup", "etl", "treinamento", "drift", "pontuacao"]):
        stage = state.get(key, {})
        status = str(stage.get("status", "nao_executado"))
        ts = str(stage.get("ultima_execucao", ""))
        with cols[idx]:
            st.markdown(
                (
                    '<div class="argos-badge">'
                    f"{icons.get(status, '⬜')} <strong>{labels[key]}</strong><br/>"
                    f"<span>{safe_ts_text(ts)}</span>"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
    st.markdown("</div>", unsafe_allow_html=True)
