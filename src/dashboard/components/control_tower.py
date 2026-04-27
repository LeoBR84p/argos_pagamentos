"""Componentes visuais da torre de controle do dashboard Argos."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from paths import GENERAL_LOG_PATH  # noqa: E402


def normalize_ts_text(value: str) -> str:
    """Normaliza timestamp ISO para exibicao compacta no painel."""
    if not value:
        return "Sem execucao"
    return value.replace("T", " ")


def status_meta(status: str) -> tuple[str, str, str, str]:
    """Mapeia status de etapa para texto, icone e classes visuais."""
    lookup = {
        "nao_executado": ("Sem execucao", "SQ", "status-pending", "status-purple"),
        "em_execucao": ("Em execucao", "RUN", "status-running", "status-warn"),
        "concluido": ("Concluido", "OK", "status-done", "status-ok"),
        "erro": ("Erro", "ERR", "status-fail", "status-critical"),
    }
    return lookup.get(status, lookup["nao_executado"])


def _event_severity(rec: dict[str, Any]) -> str:
    """Classifica severidade visual de evento com base em etapa e resultado."""
    text = f"{rec.get('etapa', '')} {rec.get('resultado', '')}".lower()
    if "erro" in text or "falha" in text or "crit" in text:
        return "critico"
    if "atenc" in text or "investig" in text or "drift" in text:
        return "atencao"
    if "concl" in text or "sucesso" in text or "ok" in text:
        return "sucesso"
    return "info"


def _event_icon(severity: str) -> str:
    """Retorna abreviacao de icone textual por severidade."""
    return {
        "sucesso": "OK",
        "info": "INFO",
        "atencao": "WARN",
        "critico": "ALR",
    }.get(severity, "INFO")


def build_recent_events(state: dict[str, Any], limit: int = 10) -> list[dict[str, str]]:
    """Le eventos recentes do log e aplica fallback com estado atual do dashboard."""
    rows: list[dict[str, str]] = []

    if GENERAL_LOG_PATH.exists():
        for line in GENERAL_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            severity = _event_severity(rec)
            timestamp = str(rec.get("timestamp", "")).replace("T", " ")
            title = str(rec.get("etapa", "Evento do pipeline"))
            detail = str(rec.get("resultado", ""))
            rows.append(
                {
                    "severity": severity,
                    "icon": _event_icon(severity),
                    "title": title if title else "Evento do pipeline",
                    "detail": detail if detail else "Atualizacao registrada.",
                    "time": timestamp[-8:] if len(timestamp) >= 8 else timestamp,
                }
            )

    rows = rows[-limit:][::-1]
    if rows:
        return rows

    fallback: list[dict[str, str]] = []
    labels = {
        "setup": "Setup",
        "etl": "ETL",
        "treinamento": "Treinamento",
        "drift": "Drift",
        "pontuacao": "Pontuacao",
    }
    for key in ["setup", "etl", "treinamento", "drift", "pontuacao"]:
        stage = state.get(key, {})
        status = str(stage.get("status", "nao_executado"))
        text, icon, _, _ = status_meta(status)
        sev = "sucesso" if status == "concluido" else "info"
        if status == "erro":
            sev = "critico"
        fallback.append(
            {
                "severity": sev,
                "icon": icon,
                "title": f"Status da etapa {labels[key]}",
                "detail": text,
                "time": normalize_ts_text(str(stage.get("ultima_execucao", "")))[-8:],
            }
        )
    return fallback[:limit]


def render_main_header(st: Any, state: dict[str, Any]) -> None:
    """Renderiza cabecalho principal da torre de controle com cards de contexto."""
    setup_state = state.get("setup", {})
    setup_status = str(setup_state.get("status", "nao_executado"))
    setup_ts = normalize_ts_text(str(setup_state.get("ultima_execucao", "")))
    status_text, _, _, status_class = status_meta(setup_status)

    c1, c2, c3, c4 = st.columns([4.2, 1.3, 1.2, 1.2])
    with c1:
        st.markdown(
            """
            <div class="argos-header-block">
              <h1>ARGOS · SAIDA DE RECURSOS</h1>
              <p>Workflow para identificacao de situacoes atipicas</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="argos-mini-card">
              <span class="mini-label">Ultima execucao</span>
              <strong>{setup_ts}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="argos-mini-card {status_class}">
              <span class="mini-label">Status</span>
              <strong>{status_text}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        now_text = datetime.now().strftime("%d %b %Y %H:%M")
        st.markdown(
            f"""
            <div class="argos-mini-card">
              <span class="mini-label">Ambiente</span>
              <strong>Producao</strong>
              <span class="mini-sub">{now_text}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_workflow_step_card(stage_key: str, label: str, stage: dict[str, Any]) -> str:
    """Gera HTML do card de uma etapa do workflow operacional."""
    status = str(stage.get("status", "nao_executado"))
    text, icon, _, status_class = status_meta(status)
    ts = normalize_ts_text(str(stage.get("ultima_execucao", "")))

    return (
        '<div class="argos-step-card">'
        f'<div class="step-top"><span class="step-icon {status_class}">{icon}</span>'
        f"<strong>{label.upper()}</strong></div>"
        f'<div class="step-status {status_class}">{text}</div>'
        f'<div class="step-ts">{ts}</div>'
        f'<div class="step-connector" data-stage="{stage_key}"></div>'
        "</div>"
    )


def render_workflow_row(st: Any, state: dict[str, Any]) -> None:
    """Renderiza cards de workflow em linha horizontal conectada."""
    labels = {
        "setup": "Setup",
        "etl": "ETL",
        "treinamento": "Treinamento",
        "drift": "Drift",
        "pontuacao": "Pontuacao",
    }
    st.markdown('<div class="argos-workflow">', unsafe_allow_html=True)
    cols = st.columns(5)
    for idx, key in enumerate(["setup", "etl", "treinamento", "drift", "pontuacao"]):
        with cols[idx]:
            st.markdown(render_workflow_step_card(key, labels[key], state.get(key, {})), unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


def render_radar_panel(st: Any, variante: str, total_models: int, critical_alerts: int) -> None:
    """Renderiza painel de radar de anomalias com SVG estatico e indicadores."""
    st.markdown(
        """
        <div class="argos-panel-title-row">
          <h3>RADAR DE ANOMALIAS</h3>
          <span class="argos-chip">Visao Geral</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="argos-radar-shell">
          <svg viewBox="0 0 320 320" role="img" aria-label="Radar de anomalias">
            <defs>
              <linearGradient id="beam" x1="0" x2="1" y1="0" y2="1">
                <stop offset="0%" stop-color="rgba(0, 248, 218, 0.35)" />
                <stop offset="100%" stop-color="rgba(0, 248, 218, 0.02)" />
              </linearGradient>
            </defs>
            <circle cx="160" cy="160" r="142" class="radar-ring" />
            <circle cx="160" cy="160" r="110" class="radar-ring" />
            <circle cx="160" cy="160" r="78" class="radar-ring" />
            <circle cx="160" cy="160" r="46" class="radar-ring" />
            <line x1="18" y1="160" x2="302" y2="160" class="radar-axis" />
            <line x1="160" y1="18" x2="160" y2="302" class="radar-axis" />
            <path d="M160,160 L268,94 A142,142 0 0 1 160,18 Z" class="radar-beam" />
            <circle cx="90" cy="132" r="6" class="radar-point-ok" />
            <circle cx="102" cy="200" r="5" class="radar-point-ok" />
            <circle cx="190" cy="210" r="6" class="radar-point-warn" />
            <circle cx="212" cy="174" r="7" class="radar-point-critical" />
          </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Modelos", str(total_models))
    m2.metric("Variante", variante)
    m3.metric("Alertas criticos", str(critical_alerts))

    st.markdown("##### ANOMALIAS (ultimas 24h)")
    st.markdown(
        """
        <svg class="argos-mini-anomaly" viewBox="0 0 320 90" role="img" aria-label="Anomalias ultimas 24h">
          <polyline points="0,70 20,60 40,62 60,45 80,50 100,38 120,52 140,35 160,42 180,28 200,33 220,26 240,30 260,18 280,22 300,10 320,12"/>
          <circle cx="320" cy="12" r="3" />
        </svg>
        """,
        unsafe_allow_html=True,
    )


def render_recent_events_panel(st: Any, state: dict[str, Any], key_suffix: str = "global") -> None:
    """Renderiza timeline vertical de eventos recentes."""
    events = build_recent_events(state, limit=10)
    st.markdown(
        """
        <div class="argos-panel-title-row">
          <h3>EVENTOS RECENTES</h3>
          <span class="argos-chip">Timeline</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="argos-events-panel">', unsafe_allow_html=True)
    for ev in events:
        severity = ev.get("severity", "info")
        icon = ev.get("icon", "INFO")
        title = ev.get("title", "Evento")
        detail = ev.get("detail", "Atualizacao registrada")
        tm = ev.get("time", "")
        st.markdown(
            (
                '<div class="argos-event-row">'
                f'<div class="event-dot sev-{severity}">{icon}</div>'
                '<div class="event-body">'
                f'<div class="event-title">{title}</div>'
                f'<div class="event-detail">{detail}</div>'
                "</div>"
                f'<div class="event-time">{tm}</div>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    st.button("Ver todos os eventos", key=f"btn_all_events_{key_suffix}", use_container_width=True)


def render_stage_side_panel(st: Any, state: dict[str, Any], stage_key: str, key_suffix: str) -> None:
    """Renderiza painel lateral padronizado com status da etapa e eventos recentes."""
    labels = {
        "setup": "Setup",
        "etl": "ETL",
        "treinamento": "Treinamento",
        "drift": "Drift",
        "pontuacao": "Pontuacao",
    }
    stage = state.get(stage_key, {})
    status = str(stage.get("status", "nao_executado"))
    status_text, icon, _, status_class = status_meta(status)
    ts = normalize_ts_text(str(stage.get("ultima_execucao", "")))

    st.markdown(
        (
            '<div class="argos-panel-title-row">'
            '<h3>PAINEL OPERACIONAL</h3>'
            '<span class="argos-chip">Contexto</span>'
            "</div>"
            '<div class="argos-side-status-card">'
            f'<div class="side-status-top"><span class="step-icon {status_class}">{icon}</span>'
            f"<strong>{labels.get(stage_key, stage_key).upper()}</strong></div>"
            f'<div class="side-status-main {status_class}">{status_text}</div>'
            f'<div class="side-status-time">{ts}</div>'
            "</div>"
        ),
        unsafe_allow_html=True,
    )

    render_recent_events_panel(st, state, key_suffix=key_suffix)
    st.button("Historico da etapa", key=f"btn_hist_{key_suffix}", use_container_width=True)


def render_footer(st: Any) -> None:
    """Renderiza rodape discreto do painel de torre de controle."""
    st.markdown(
        """
        <div class="argos-footer">
          <span class="footer-brand">TORRE DE CONTROLE ARGOS</span>
          <span class="footer-mid">MONITORAMENTO CONTINUO · DETECCAO DE ANOMALIAS · INTELIGENCIA EM TEMPO REAL</span>
          <span class="footer-version">VERSAO 2.0.0 <i class="footer-dot"></i></span>
        </div>
        """,
        unsafe_allow_html=True,
    )
