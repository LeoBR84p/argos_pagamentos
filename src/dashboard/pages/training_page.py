"""Aba Treinamento: embeddings, ciclo de contamination, redes neurais e metricas."""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from config import EMBEDDING_DIM_IK, END_TRAIN, START_TRAIN  # noqa: E402
from paths import ANALYZE_DIR, GENERAL_LOG_PATH, MODEL_ARTIFACTS_DIR, PROJ_DIR, SRC_DIR  # noqa: E402

from dashboard.components.control_tower import render_stage_side_panel  # noqa: E402
from dashboard.components.history_table import render_history_expander  # noqa: E402
from dashboard.components.step_helpers import (  # noqa: E402
    EXECUTED_FILE,
    render_step_buttons,
    to_date,
)
from dashboard.config_editor import save_config_updates  # noqa: E402
from dashboard.orchestrator import run_pipeline_step, run_steps_parallel  # noqa: E402
from dashboard.prerequisites import check_prerequisites  # noqa: E402

FIRST_ROUND = [
    "models/_isoforest.py",
    "models/_lof.py",
    "models/_hbos.py",
    "models/_copod.py",
    "models/_ecod.py",
    "models/_eif.py",
    "models/_fastabod.py",
    "models/_gmm.py",
    "models/_knn.py",
    "models/_kdeadaptive.py",
    "models/_mcd.py",
    "models/_iqr.py",
    "models/_benford.py",
    "models/_benfordregression.py",
]

SECOND_ROUND = [
    "models/_isoforest.py",
    "models/_lof.py",
    "models/_hbos.py",
    "models/_copod.py",
    "models/_ecod.py",
    "models/_eif.py",
    "models/_fastabod.py",
    "models/_gmm.py",
    "models/_knn.py",
    "models/_kdeadaptive.py",
    "models/_mcd.py",
    "models/_benfordregression.py",
]

_EMBED_STATUS_STEPS = [
    ("Analisar", "analyze_embedding.py"),
    ("Aplicar", "set_embedding.py"),
    ("Treinar", "train_embedding_ik.py"),
]

EMBEDDING_LOGS_STATE_KEY = "training_embedding_logs"
EMBEDDING_REPORT_STATE_KEY = "training_embedding_report"
EMBEDDING_PANEL_EXPANDED_KEY = "training_embedding_panel_expanded"


def render_training_tab(st: Any, state: dict[str, Any]) -> None:
    """Renderiza aba de treinamento com datas, embeddings, ciclo e redes neurais."""
    st.markdown(
        """
        <div class="argos-tab-hero tab-training">
          <span class="hero-icon"></span>
          <div>
            <p class="hero-title">TREINAMENTO</p>
            <p class="hero-sub">Embeddings, modelos e contamination</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([2.45, 1.15])

    with left:
        st.markdown(
            '<div class="argos-section-title sec-training"><span class="section-icon"></span>TREINAMENTO DE MODELOS</div>',
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)
        start_train = col1.date_input(
            "Inicio treino", value=to_date(START_TRAIN), format="DD/MM/YYYY", key="dt_start_train"
        )
        end_train = col2.date_input(
            "Fim treino", value=to_date(END_TRAIN), format="DD/MM/YYYY", key="dt_end_train"
        )
        if st.button("Salvar datas de treino", key="save_train_dates"):
            backup = save_config_updates(
                {"START_TRAIN": start_train.isoformat(), "END_TRAIN": end_train.isoformat()},
                executed_file=EXECUTED_FILE,
            )
            if backup is None:
                st.info("Datas de treino sem alteracao.")
            else:
                st.success(f"Datas de treino salvas. Backup: {backup.name}")

        with st.container(border=False):
            st.markdown('<div class="argos-group-shell">', unsafe_allow_html=True)
            st.markdown('<div class="argos-section-title sec-training"><span class="section-icon"></span>EMBEDDINGS (AVANCADO)</div>', unsafe_allow_html=True)
            _render_embedding_advanced_section(st, state)
            st.markdown("</div>", unsafe_allow_html=True)

        with st.container(border=False):
            st.markdown('<div class="argos-group-shell">', unsafe_allow_html=True)
            st.markdown('<div class="argos-section-title sec-training"><span class="section-icon"></span>MODELOS ESTATISTICOS E GEOMETRICOS</div>', unsafe_allow_html=True)
            if st.button("Treinar modelos estatisticos/geometricos", key="train_round_1"):
                run_steps_parallel(
                    stage_key="treinamento",
                    scripts=FIRST_ROUND,
                    etapa_prefix="1/4 - treino rodada 1",
                    executed_file=EXECUTED_FILE,
                    st=st,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with st.container(border=False):
            st.markdown('<div class="argos-group-shell">', unsafe_allow_html=True)
            st.markdown('<div class="argos-section-title sec-training"><span class="section-icon"></span>CICLO DE CONTAMINATION</div>', unsafe_allow_html=True)
            render_step_buttons(
                st,
                stage_key="treinamento",
                state=state,
                steps=[
                    ("Analisar contamination", "analyze_contamination.py", "2/4 - analyze_contamination"),
                    ("Aplicar contamination", "set_contamination.py", "3/4 - set_contamination"),
                ],
            )

            if st.button("Retreinar modelos apos contamination", key="train_round_2"):
                run_steps_parallel(
                    stage_key="treinamento",
                    scripts=SECOND_ROUND,
                    etapa_prefix="4/4 - treino rodada 2",
                    executed_file=EXECUTED_FILE,
                    st=st,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with st.container(border=False):
            st.markdown('<div class="argos-group-shell">', unsafe_allow_html=True)
            st.markdown('<div class="argos-section-title sec-training"><span class="section-icon"></span>REDES NEURAIS</div>', unsafe_allow_html=True)
            render_step_buttons(
                st,
                stage_key="treinamento",
                state=state,
                steps=[
                    ("Treinar Autoencoder", "models/_autoencoder.py", "extra - autoencoder"),
                    ("Treinar TCN Autoencoder", "models/_tcnautoencoder.py", "extra - tcnautoencoder"),
                ],
            )
            st.markdown("</div>", unsafe_allow_html=True)

        render_training_metrics_table(st)

        render_history_expander(
            st,
            "treinamento",
            scripts=[
                "train_embedding_ik.py", "analyze_embedding.py", "set_embedding.py",
                "analyze_contamination.py", "set_contamination.py",
                "_isoforest.py", "_lof.py", "_hbos.py", "_copod.py", "_ecod.py",
                "_eif.py", "_fastabod.py", "_gmm.py", "_knn.py", "_kdeadaptive.py",
                "_mcd.py", "_iqr.py", "_benford.py", "_benfordregression.py",
                "_autoencoder.py", "_tcnautoencoder.py",
            ],
        )

    with right:
        render_stage_side_panel(st, state, stage_key="treinamento", key_suffix="treinamento")


def _render_embedding_advanced_section(st: Any, state: dict[str, Any]) -> None:
    """Renderiza painel de embeddings com controles e secao de analises colapsavel."""
    _ = state

    if EMBEDDING_PANEL_EXPANDED_KEY not in st.session_state:
        st.session_state[EMBEDDING_PANEL_EXPANDED_KEY] = False

    analyze_ok, analyze_missing = check_prerequisites("analyze_embedding.py")
    apply_ok, apply_missing = check_prerequisites("set_embedding.py")
    train_ok, train_missing = check_prerequisites("train_embedding_ik.py")

    col_analyze, col_dim, col_save, col_apply, col_train, col_toggle = st.columns(
        [1.1, 1.3, 1.0, 1.0, 1.0, 0.7], vertical_alignment="bottom"
    )

    if col_analyze.button(
        "Analisar",
        key="btn_training_embed_analyze",
        disabled=not analyze_ok,
        help=("Pre-requisitos: " + ", ".join(analyze_missing)) if analyze_missing else None,
        use_container_width=True,
    ):
        _run_embedding_step(st, "Analisar", "analyze_embedding.py", "0/7 - analyze_embedding")

    embedding_dim = int(
        col_dim.number_input(
            "Dimensao embedding",
            min_value=2,
            max_value=256,
            value=int(EMBEDDING_DIM_IK),
            step=1,
            key="training_embedding_dim",
        )
    )

    if col_save.button(
        "Salvar dimensao",
        key="btn_training_save_embedding_dim",
        use_container_width=True,
    ):
        decision_path, backup = _save_embedding_dimension_and_apply(embedding_dim)
        if backup is None:
            st.info(f"Dimensao mantida. Registro: {decision_path.name}.")
        else:
            st.success(f"Dimensao aplicada. Backup: {backup.name}")

    if col_apply.button(
        "Aplicar",
        key="btn_training_embed_apply",
        disabled=not apply_ok,
        help=("Pre-requisitos: " + ", ".join(apply_missing)) if apply_missing else None,
        use_container_width=True,
    ):
        _run_embedding_step(st, "Aplicar", "set_embedding.py", "0/7 - set_embedding")

    if col_train.button(
        "Treinar",
        key="btn_training_embed_train_ik",
        disabled=not train_ok,
        help=("Pre-requisitos: " + ", ".join(train_missing)) if train_missing else None,
        use_container_width=True,
    ):
        _run_embedding_step(st, "Treinar", "train_embedding_ik.py", "0/7 - train_embedding_ik")

    expanded = bool(st.session_state.get(EMBEDDING_PANEL_EXPANDED_KEY, False))
    toggle_label = "\u25be Ver" if not expanded else "\u25b4 Menos"
    if col_toggle.button(toggle_label, key="btn_training_embed_toggle", use_container_width=True):
        st.session_state[EMBEDDING_PANEL_EXPANDED_KEY] = not expanded
        expanded = not expanded

    if expanded:
        _render_embedding_expanded_details(st)


def _render_embedding_expanded_details(st: Any) -> None:
    """Renderiza secao expandida: badges de status e graficos Plotly de variancia."""
    st.markdown('<div class="argos-embedding-details">', unsafe_allow_html=True)

    logs = st.session_state.get(EMBEDDING_LOGS_STATE_KEY, {})
    badges: list[str] = []
    for label, script_rel in _EMBED_STATUS_STEPS:
        rec = logs.get(script_rel)
        if rec is None:
            css = "emb-badge emb-badge-pending"
            txt = f"<strong>{label}</strong>&nbsp; Aguardando"
        elif rec.get("ok"):
            ts = str(rec.get("executed_at", ""))
            css = "emb-badge emb-badge-ok"
            txt = f"<strong>{label}</strong>&nbsp; OK &mdash; {ts}"
        else:
            ts = str(rec.get("executed_at", ""))
            css = "emb-badge emb-badge-error"
            txt = f"<strong>{label}</strong>&nbsp; ERRO &mdash; {ts}"
        badges.append(f'<span class="{css}">{txt}</span>')
    st.markdown(
        '<div class="emb-status-row">' + "".join(badges) + "</div>",
        unsafe_allow_html=True,
    )

    analysis_path = _resolve_report_path(st.session_state.get(EMBEDDING_REPORT_STATE_KEY))
    if analysis_path is None:
        analysis_path = _latest_file(ANALYZE_DIR.glob("embedding_size_analysis_*.json"))

    if analysis_path is not None:
        try:
            analysis: dict[str, Any] = json.loads(analysis_path.read_text(encoding="utf-8"))
        except Exception:
            analysis = {}
        if analysis:
            _render_embedding_coverage_cards(st, analysis)
            fig_areas, fig_destinos = _build_variance_plotly_charts(analysis)
            g1, g2 = st.columns(2)
            with g1:
                st.markdown('<p class="argos-chart-title">Areas &mdash; Criterio 1 (Variancia)</p>', unsafe_allow_html=True)
                st.plotly_chart(fig_areas, use_container_width=True, key="emb_chart_areas")
            with g2:
                st.markdown('<p class="argos-chart-title">Destinos &mdash; Criterio 1 (Variancia)</p>', unsafe_allow_html=True)
                st.plotly_chart(fig_destinos, use_container_width=True, key="emb_chart_destinos")

    st.markdown("</div>", unsafe_allow_html=True)


def _render_embedding_coverage_cards(st: Any, analysis: dict[str, Any]) -> None:
    """Renderiza mini-cards com cobertura de OOV e treino para areas e destinos."""
    def _card(entity: str, block: dict[str, Any]) -> str:
        """Gera HTML do mini-card para uma entidade."""
        n_total = int(block.get("n_total") or 0)
        n_included = int(block.get("n_included") or 0)
        n_excl = int(block.get("n_excluded_rare") or 0)
        pct_oov = (n_excl / n_total * 100) if n_total > 0 else 0.0
        sev = "emb-oov-warn" if pct_oov >= 20 else ("emb-oov-ok" if pct_oov < 10 else "emb-oov-mid")
        return (
            f'<div class="argos-mini-card">'
            f'<span class="mini-label">{entity}</span>'
            f'<strong>{n_excl:,} OOV / excluidos</strong>'
            f'<span class="mini-sub emb-oov-pct {sev}">{pct_oov:.1f}% do total ({n_total:,})</span>'
            f'<span class="mini-sub">{n_included:,} incluidos no treino</span>'
            f'</div>'
        )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(_card("Destinos", analysis.get("accounts", {})), unsafe_allow_html=True)
    with c2:
        st.markdown(_card("Areas / Depto", analysis.get("units", {})), unsafe_allow_html=True)


def _build_variance_plotly_charts(analysis: dict[str, Any]) -> tuple[Any, Any]:
    """Constroi figuras Plotly de variancia para Areas e Destinos a partir do JSON de analise."""
    import plotly.graph_objects as go  # noqa: PLC0415

    def _make_fig(crit: dict[str, Any]) -> Any:
        """Constroi figura Plotly individual para um criterio de variancia."""
        ks = list(crit.get("k_candidates", []))
        cumvar = list(crit.get("cumvar", []))
        delta = list(crit.get("delta", []))
        elbow_k = crit.get("elbow_k")

        fig = go.Figure()
        if ks:
            fig.add_trace(go.Bar(
                x=ks, y=delta, name="delta componente",
                marker_color="rgba(45,199,255,0.25)",
                marker_line_color="rgba(45,199,255,0.5)",
                marker_line_width=0.5,
                yaxis="y2",
            ))
            fig.add_trace(go.Scatter(
                x=ks, y=cumvar, mode="lines+markers",
                name="variancia acumulada",
                line=dict(color="#00f0dc", width=2.2),
                marker=dict(size=5, color="#00f0dc", line=dict(color="#07111e", width=1)),
            ))
            fig.add_hline(
                y=0.55, line_dash="dash", line_color="#00d793", line_width=1.2,
                annotation_text="55%", annotation_position="right",
                annotation_font=dict(color="#00d793", size=10),
            )
            if elbow_k is not None:
                fig.add_vline(
                    x=float(elbow_k), line_dash="dash", line_color="#ff5d5d", line_width=1.5,
                    annotation_text=f"k={elbow_k}",
                    annotation_position="top right",
                    annotation_font=dict(color="#ff5d5d", size=10),
                )

        axis_style: dict[str, Any] = dict(
            gridcolor="rgba(56,120,160,0.18)",
            color="#8fa6bc",
            tickfont=dict(color="#8fa6bc", size=10),
            linecolor="rgba(56,120,160,0.3)",
            zerolinecolor="rgba(56,120,160,0.15)",
        )
        fig.update_layout(
            height=230,
            margin=dict(l=8, r=8, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(8,24,42,0.55)",
            font=dict(family="Titillium Web, sans-serif", color="#8fa6bc", size=10),
            legend=dict(
                orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                font=dict(size=9, color="#8fa6bc"), bgcolor="rgba(0,0,0,0)",
                itemsizing="constant",
            ),
            xaxis=dict(title=dict(text="k", font=dict(size=10, color="#8fa6bc")), **axis_style),
            yaxis=dict(
                title=dict(text="variancia acumulada", font=dict(size=10, color="#8fa6bc")),
                range=[0, 1.05], **axis_style,
            ),
            yaxis2=dict(
                title=dict(text="delta", font=dict(size=10, color="#8fa6bc")),
                overlaying="y", side="right",
                color="#8fa6bc", tickfont=dict(color="#8fa6bc", size=10),
                showgrid=False, linecolor="rgba(56,120,160,0.3)",
            ),
            barmode="overlay",
            modebar=dict(bgcolor="rgba(0,0,0,0)", color="#8fa6bc", activecolor="#00f0dc"),
            modebar_remove=["lasso2d", "select2d"],
        )
        return fig

    fig_areas = _make_fig(analysis.get("units", {}).get("criterion_variance", {}))
    fig_destinos = _make_fig(analysis.get("accounts", {}).get("criterion_variance", {}))
    return fig_areas, fig_destinos


def _run_embedding_step(st: Any, label: str, script_rel: str, etapa: str) -> None:
    """Executa uma etapa de embedding e registra status em sessao."""
    ok, _ = run_pipeline_step(
        stage_key="treinamento",
        script_rel=script_rel,
        etapa=etapa,
        executed_file=EXECUTED_FILE,
        st=st,
    )

    logs = st.session_state.setdefault(EMBEDDING_LOGS_STATE_KEY, {})
    logs[script_rel] = {
        "ok": bool(ok),
        "executed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if script_rel == "analyze_embedding.py" and ok:
        latest_json = _latest_file(ANALYZE_DIR.glob("embedding_size_analysis_*.json"))
        if latest_json is not None:
            st.session_state[EMBEDDING_REPORT_STATE_KEY] = str(latest_json)

    if ok:
        st.success(f"{label} concluido.")
    else:
        st.error(f"{label} falhou.")


def _save_embedding_dimension_and_apply(embedding_dim: int) -> tuple[Path, Path | None]:
    """Salva dimensao de embedding no config e gera registro src/analyze/embedding_decisions.json."""
    analysis_path = _latest_file(ANALYZE_DIR.glob("embedding_size_analysis_*.json"))
    analysis_rel = ""
    if analysis_path is not None:
        try:
            analysis_rel = str(analysis_path.relative_to(PROJ_DIR)).replace("\\", "/")
        except Exception:
            analysis_rel = str(analysis_path).replace("\\", "/")

    justification = f"Dimensao definida e aplicada via dashboard: {int(embedding_dim)}."
    decision_payload = {
        "_metadata": {
            "analysis_file": analysis_rel or "output/analyze/embedding_size_analysis_manual.json",
            "analyst": "dashboard",
            "decision_date": datetime.now().strftime("%Y-%m-%d"),
            "justification": justification,
            "approved": True,
        },
        "ik_embedding_dim": int(embedding_dim),
        "justification": justification,
    }

    decision_dir = SRC_DIR / "analyze"
    decision_dir.mkdir(parents=True, exist_ok=True)
    decision_path = decision_dir / "embedding_decisions.json"
    decision_path.write_text(
        json.dumps(decision_payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    backup = save_config_updates(
        {
            "EMBEDDING_DIM_IK": int(embedding_dim),
        },
        executed_file=EXECUTED_FILE,
    )
    return decision_path, backup


def _latest_file(paths: Any) -> Path | None:
    """Retorna o arquivo mais recente de um iteravel de caminhos existentes."""
    items = [p for p in paths if isinstance(p, Path) and p.exists()]
    if not items:
        return None
    return max(items, key=lambda item: item.stat().st_mtime)


def _resolve_report_path(raw_path: Any) -> Path | None:
    """Converte caminho salvo em sessao para Path valido, quando existente."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    path = Path(raw_path)
    return path if path.exists() else None


def render_training_metrics_table(st: Any) -> None:
    """Renderiza tabela com metricas pos-treinamento por modelo."""
    metas = sorted(MODEL_ARTIFACTS_DIR.glob("*_meta.json"))
    if not metas:
        return

    rows: list[dict[str, Any]] = []
    durations = last_durations_by_script()
    for meta_path in metas:
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        nome = meta_path.stem.replace("_meta", "")
        params = data.get("parameters", {}) or {}
        contam = params.get("contamination")
        rows_train = data.get("training_rows_fit") or data.get("training_rows")
        period = data.get("training_period", "")
        if isinstance(period, dict):
            period = f"{period.get('start', '')} a {period.get('end', '')}"
        rows.append(
            {
                "modelo": nome,
                "tipo": data.get("model_type", ""),
                "created_at": (data.get("created_at", "") or "").replace("T", " "),
                "contamination": contam if contam is not None else "",
                "linhas_fit": rows_train if rows_train is not None else "",
                "periodo": str(period),
                "duracao_ult_s": durations.get(nome, ""),
            }
        )
    if not rows:
        return
    import pandas as pd  # noqa: PLC0415
    with st.expander("Metricas pos-treinamento por modelo", expanded=False):
        df = pd.DataFrame(rows)
        if "contamination" in df.columns:
            contam_num = pd.to_numeric(df["contamination"], errors="coerce")
            df["contamination"] = contam_num.map(lambda v: f"{v:.4f}" if pd.notna(v) else "")

        for col in df.columns:
            if str(df[col].dtype) == "object":
                df[col] = df[col].fillna("").astype(str)

        st.dataframe(df)


def last_durations_by_script() -> dict[str, float]:
    """Le pipeline_log.jsonl e retorna a duracao mais recente por modelo."""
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
            except Exception:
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
    except Exception:
        return out
    return out
