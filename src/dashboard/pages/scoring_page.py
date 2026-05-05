"""Aba Pontuacao: pipeline de score com IA opcional, KPIs e build_db."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from config import END_FIT, START_FIT  # noqa: E402
from helpers import get_general_logger  # noqa: E402
from paths import OUTPUT_DIR  # noqa: E402

from dashboard.components.control_tower import render_stage_side_panel  # noqa: E402
from dashboard.components.history_table import render_history_expander  # noqa: E402
from dashboard.components.log_viewer import latest_outputs  # noqa: E402
from dashboard.components.step_helpers import EXECUTED_FILE, to_date  # noqa: E402
from dashboard.config_editor import save_config_updates  # noqa: E402
from dashboard.orchestrator import run_pipeline_step, run_step_sequence  # noqa: E402
from dashboard.prerequisites import check_prerequisites  # noqa: E402


def render_scoring_tab(st: Any, state: dict[str, Any]) -> None:
    """Renderiza aba de pontuacao com datas, IA opcional, KPIs, dashboard analitico."""
    st.markdown(
        """
        <div class="argos-tab-hero tab-score">
          <span class="hero-icon"></span>
          <div>
            <p class="hero-title">PONTUACAO</p>
            <p class="hero-sub">Predict, kpis e rastreabilidade de saida</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([2.45, 1.15])

    with left:
        st.markdown(
            '<div class="argos-section-title sec-score"><span class="section-icon"></span>PONTUACAO E INVESTIGACAO</div>',
            unsafe_allow_html=True,
        )

        col1, col2 = st.columns(2)
        start_fit = col1.date_input(
            "Inicio fit", value=to_date(START_FIT), format="DD/MM/YYYY", key="dt_start_fit"
        )
        end_fit = col2.date_input(
            "Fim fit", value=to_date(END_FIT), format="DD/MM/YYYY", key="dt_end_fit"
        )
        if st.button("Salvar datas de fit", key="save_fit_dates"):
            backup = save_config_updates(
                {"START_FIT": start_fit.isoformat(), "END_FIT": end_fit.isoformat()},
                executed_file=EXECUTED_FILE,
            )
            if backup is None:
                st.info("Datas de fit sem alteracao.")
            else:
                st.success(f"Datas de fit salvas. Backup: {backup.name}")

        st.markdown('<div class="argos-section-title sec-score"><span class="section-icon"></span>PIPELINE DE PONTUACAO</div>', unsafe_allow_html=True)
        incluir_ia = st.checkbox("Incluir analise de IA (analyze_ia.py)", value=False, key="chk_ia")
        base_steps: list[tuple[str, str]] = [
            ("probability.py", "1/3 - probability"),
            ("outcome_reader.py", "2/3 - outcome_reader"),
        ]
        if incluir_ia:
            base_steps.append(("analyze_ia.py", "3/3 - analyze_ia"))

        can_run = all(check_prerequisites(s[0])[0] for s in base_steps)
        missing_summary: list[str] = []
        for s in base_steps:
            ok_pre, miss = check_prerequisites(s[0])
            if not ok_pre:
                missing_summary.extend(miss)
        if not can_run and missing_summary:
            st.info("Pre-requisitos pendentes: " + ", ".join(sorted(set(missing_summary))))

        if st.button("Executar Pontuacao", key="run_scoring", disabled=not can_run):
            run_step_sequence(
                stage_key="pontuacao",
                steps=base_steps,
                executed_file=EXECUTED_FILE,
                st=st,
            )

        st.markdown('<div class="argos-section-title sec-score"><span class="section-icon"></span>KPIS DE PONTUACAO</div>', unsafe_allow_html=True)
        kpis = scoring_kpis()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total lancamentos", kpis["total_lancamentos"])
        k2.metric("Total atipicos", kpis["total_atipicos"])
        k3.metric("Score medio", kpis["score_medio"])
        k4.metric("Valor em risco (R$)", kpis["valor_risco"])

        st.markdown('<div class="argos-section-title sec-score"><span class="section-icon"></span>ACOES ADICIONAIS</div>', unsafe_allow_html=True)
        rebuild_ok, rebuild_miss = check_prerequisites("build_db.py")
        if st.button("Reconstruir banco analitico", key="rebuild_db", disabled=not rebuild_ok):
            ok, output = run_pipeline_step(
                stage_key="pontuacao",
                script_rel="build_db.py",
                etapa="extra - build_db",
                executed_file=EXECUTED_FILE,
                st=st,
            )
            if ok:
                st.success("Banco analitico reconstruido.")
            else:
                st.error("Falha ao reconstruir banco.")
                with st.expander("Saida completa"):
                    st.code(output, language="text")
        if not rebuild_ok and rebuild_miss:
            st.caption("Faltando: " + ", ".join(rebuild_miss))

        st.markdown('<div class="argos-section-title sec-score"><span class="section-icon"></span>ULTIMOS ARTEFATOS DE SAIDA</div>', unsafe_allow_html=True)
        latest = latest_outputs()
        if not latest:
            st.info("Nenhum arquivo encontrado em output/ e output/analyze/.")
        else:
            import pandas as pd  # noqa: PLC0415
            st.dataframe(pd.DataFrame(latest))

        render_history_expander(
            st,
            "pontuacao",
            scripts=["probability.py", "outcome_reader.py", "analyze_ia.py", "build_db.py"],
        )

    with right:
        render_stage_side_panel(st, state, stage_key="pontuacao", key_suffix="pontuacao")


def scoring_kpis() -> dict[str, str]:
    """Calcula KPIs do parquet mais recente em `output/analyze/`.

    Le o parquet mais recente e devolve, como strings ja formatadas para a UI:
    `total_lancamentos` (linhas), `total_atipicos` (sum da flag detectada),
    `score_medio` (4 casas) e `valor_risco` (soma do valor para flag==1).
    Quando o diretorio nao existe, nao ha parquets, ou a leitura falha, retorna
    placeholders `"—"` e registra a causa em log para diagnostico.
    """
    defaults: dict[str, str] = {
        "total_lancamentos": "—",
        "total_atipicos": "—",
        "score_medio": "—",
        "valor_risco": "—",
    }
    analyze_dir = OUTPUT_DIR / "analyze"
    if not analyze_dir.exists():
        return defaults

    import pandas as pd  # noqa: PLC0415
    parquets = sorted(analyze_dir.glob("*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not parquets:
        return defaults

    try:
        df = pd.read_parquet(parquets[0])
        n_total = len(df)
        score_col = next((c for c in ["score", "score_final", "p_atipico"] if c in df.columns), None)
        val_col = next((c for c in ["mont_mi", "valor", "mont"] if c in df.columns), None)
        flag_col = next((c for c in ["atipico", "flag", "is_atipico"] if c in df.columns), None)
        n_atipico = int(df[flag_col].sum()) if flag_col else "—"
        score_med = f"{df[score_col].mean():.4f}" if score_col else "—"
        if val_col and flag_col:
            valor_risco = f"{df.loc[df[flag_col] == 1, val_col].sum():,.0f}"
        else:
            valor_risco = "—"
        return {
            "total_lancamentos": str(n_total),
            "total_atipicos": str(n_atipico),
            "score_medio": score_med,
            "valor_risco": valor_risco,
        }
    except Exception as exc:  # noqa: BLE001 - falha de leitura cai para defaults com log
        get_general_logger(__file__).warning(
            "falha ao computar KPIs de pontuacao em %s: %s", parquets[0].name, exc
        )
        return defaults


# Funcao open_dashboard_analitico removida: o diretorio src/dashboard2/ nao
# existe mais e a chamada gerava erro em runtime.
