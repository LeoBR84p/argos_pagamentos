"""Aba Drift: execucao do drift_monitor, alertas, tabela e heatmap por celula."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from paths import LOG_DIR  # noqa: E402

from dashboard.components.control_tower import render_stage_side_panel  # noqa: E402
from dashboard.components.history_table import render_history_expander  # noqa: E402
from dashboard.components.log_viewer import read_tail_text  # noqa: E402
from dashboard.components.step_helpers import render_step_buttons  # noqa: E402


def render_drift_tab(st: Any, state: dict[str, Any]) -> None:
    """Renderiza aba de drift com execucao, alertas, tabela e heatmap por celula."""
    st.markdown(
        """
        <div class="argos-tab-hero tab-drift">
          <span class="hero-icon"></span>
          <div>
            <p class="hero-title">DRIFT</p>
            <p class="hero-sub">Monitoramento de estabilidade do painel</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([2.45, 1.15])

    with left:
        st.markdown(
            '<div class="argos-section-title sec-drift"><span class="section-icon"></span>DRIFT E ESTABILIDADE</div>',
            unsafe_allow_html=True,
        )

        render_step_buttons(
            st,
            stage_key="drift",
            state=state,
            steps=[("Rodar drift_monitor.py", "dashboard/drift_monitor.py", "1/1 - drift_monitor")],
        )

        drift_log = LOG_DIR / "drift_monitor.jsonl"
        if not drift_log.exists():
            st.info("Drift monitor ainda nao foi executado.")
            return

        detail = parse_drift_detail(drift_log)
        if detail is None:
            st.info("Nenhum detalhe de execucao encontrado no log.")
            st.markdown('<div class="argos-section-title sec-drift"><span class="section-icon"></span>LOG BRUTO (ULTIMAS 20 LINHAS)</div>', unsafe_allow_html=True)
            st.code(read_tail_text(drift_log, lines=20), language="json")
            return

        has_drift = detail.get("has_drift", False)
        n_alarme = detail.get("n_alarme", 0)
        n_investigar = detail.get("n_investigar", 0)
        n_atencao = detail.get("n_atencao", 0)
        if has_drift:
            st.error(
                f"ALARME: drift significativo detectado — {n_alarme} feature(s) em alarme, "
                f"{n_investigar} em investigacao."
            )
        elif n_investigar > 0 or n_atencao > 0:
            st.warning(
                f"Atencao: {n_investigar} feature(s) em investigacao, {n_atencao} em atencao. "
                "Sem alarme global."
            )
        else:
            st.success("Distribuicoes estaveis. Nenhuma feature em alerta.")

        features = detail.get("features", [])
        if features:
            import pandas as pd  # noqa: PLC0415
            st.markdown('<div class="argos-section-title sec-drift"><span class="section-icon"></span>DRIFT GLOBAL POR FEATURE</div>', unsafe_allow_html=True)
            df = pd.DataFrame(features)
            cols_order = [c for c in ["feature", "metrica", "psi", "ks", "jsd", "classificacao"] if c in df.columns]
            st.dataframe(df[cols_order] if cols_order else df)

        trend = parse_drift_trend(drift_log)
        if len(trend) > 1:
            import pandas as pd  # noqa: PLC0415
            st.markdown('<div class="argos-section-title sec-drift"><span class="section-icon"></span>TENDENCIA PSI MEDIO AO LONGO DO TEMPO</div>', unsafe_allow_html=True)
            df_trend = pd.DataFrame(trend)
            st.line_chart(df_trend.set_index("timestamp")["psi_medio"])

        render_drift_heatmap(st, drift_log)
        render_history_expander(
            st, "drift", scripts=["dashboard/drift_monitor.py", "drift_monitor.py"]
        )

    with right:
        render_stage_side_panel(st, state, stage_key="drift", key_suffix="drift")


def parse_drift_detail(path: Path) -> dict[str, Any] | None:
    """Le o ultimo registro de detalhe global do drift_monitor.jsonl."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("tipo") == "detalhe_global":
            return rec
    return None


def parse_drift_trend(path: Path) -> list[dict[str, Any]]:
    """Le `drift_monitor.jsonl` e devolve serie temporal agregada de PSI.

    Para cada registro `detalhe_global` extrai-se a lista de PSIs por feature.
    Como todas as features sao computadas sobre o mesmo dataset (mesmo n_train
    e n_fit), pesos sao uniformes e a media aritmetica equivale a media
    ponderada por amostra. Adicionalmente devolve-se `psi_max`, que e o sinal
    mais sensivel a drift concentrada em poucas features (recomendado para
    deteccao precoce). Cada elemento do retorno contem `timestamp`,
    `psi_medio`, `psi_max` e `n_features`.
    """
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("tipo") != "detalhe_global":
            continue
        features = rec.get("features", [])
        psi_vals = [
            float(f.get("psi"))
            for f in features
            if isinstance(f.get("psi"), (int, float))
        ]
        if not psi_vals:
            continue
        rows.append(
            {
                "timestamp": rec.get("timestamp", ""),
                "psi_medio": sum(psi_vals) / len(psi_vals),
                "psi_max": max(psi_vals),
                "n_features": len(psi_vals),
            }
        )
    return rows


def parse_drift_cells(path: Path) -> dict[str, Any] | None:
    """Le o ultimo registro de detalhe por celula do drift_monitor.jsonl."""
    if not path.exists():
        return None
    for line in reversed(path.read_text(encoding="utf-8", errors="replace").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("tipo") == "detalhe_celulas":
            return rec
    return None


def render_drift_heatmap(st: Any, log_path: Path) -> None:
    """Renderiza heatmap de PSI medio por celula area_depto x destino."""
    detail_cells = parse_drift_cells(log_path)
    if detail_cells is None:
        return
    cells = detail_cells.get("celulas", [])
    if not cells:
        return
    import pandas as pd  # noqa: PLC0415
    df = pd.DataFrame(cells)
    if df.empty or "psi_medio" not in df.columns:
        return
    pivot = df.pivot_table(
        index="area_depto",
        columns="destino",
        values="psi_medio",
        aggfunc="mean",
    )
    st.markdown("#### Heatmap PSI medio por celula (area_depto x destino)")
    st.caption(f"Celulas insuficientes (n < minimo): {detail_cells.get('celulas_insuficientes', 0)}")
    try:
        styled = pivot.style.background_gradient(cmap="OrRd", axis=None).format("{:.3f}")
        st.dataframe(styled)
    except Exception:
        st.dataframe(pivot.round(3))
