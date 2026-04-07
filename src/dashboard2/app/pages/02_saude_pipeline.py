from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from dashboard2.app.data_access import render_component_ia_panel, run_query


TAB_ID = "tab_saude_pipeline"


def render(st: Any, px: Any, conn: Any, manifest: dict[str, Any]) -> None:
    """Renderiza monitoramento de saúde do pipeline."""
    st.subheader("Aba Saúde do Pipeline")

    st.markdown("#### sp_matriz_status")
    status_rows = []
    for key in ["painel_score", "base_bp", "analise", "ia_report", "pipeline_log", "drift_log", "coverage_index"]:
        digest = manifest.get("hashes", {}).get(key, "")
        status_rows.append({"artefato": key, "status": "ok" if digest else "faltante", "hash": digest})
    st.dataframe(status_rows, use_container_width=True)

    st.markdown("#### sp_freshness")
    updated_at = str(manifest.get("updated_at", ""))
    now_iso = datetime.now().isoformat(timespec="seconds")
    st.dataframe([{"updated_at_manifest": updated_at, "now": now_iso}], use_container_width=True)

    st.markdown("#### sp_gantt_execucao")
    logs = run_query(conn, "SELECT arquivo, etapa, inicio, fim FROM fact_pipeline_log LIMIT 1000")
    if not logs.empty and {"arquivo", "inicio", "fim"}.issubset(set(logs.columns)):
        gantt = logs.copy()
        gantt["inicio"] = pd.to_datetime(gantt["inicio"], errors="coerce")
        gantt["fim"] = pd.to_datetime(gantt["fim"], errors="coerce")
        gantt = gantt[gantt["inicio"].notna() & gantt["fim"].notna()].copy()
        if not gantt.empty:
            # Simplifica leitura: uma barra por arquivo com janela total de execução.
            simple = (
                gantt.groupby("arquivo", dropna=False)
                .agg(inicio=("inicio", "min"), fim=("fim", "max"), etapas=("etapa", "nunique"))
                .reset_index()
                .sort_values("inicio", ascending=False)
                .head(20)
            )
            fig_gantt = px.timeline(simple, x_start="inicio", x_end="fim", y="arquivo", color="etapas")
            fig_gantt.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_gantt, use_container_width=True)
    st.dataframe(logs, use_container_width=True)

    st.markdown("#### sp_metricas_resultado")
    metricas = run_query(conn, "SELECT arquivo, etapa, resultado FROM fact_pipeline_log LIMIT 300")
    st.dataframe(metricas, use_container_width=True)

    st.markdown("#### sp_cobertura_etapas")
    cob = run_query(
        conn,
        """
        SELECT etapa, COUNT(*) AS qtd
        FROM fact_pipeline_log
        GROUP BY etapa
        ORDER BY qtd DESC
        """,
    )
    if not cob.empty:
        fig_cob = px.bar(cob, x="etapa", y="qtd")
        st.plotly_chart(fig_cob, use_container_width=True)

    st.markdown("#### sp_alerta_regressao")
    if not logs.empty and {"arquivo", "inicio", "fim"}.issubset(set(logs.columns)):
        baseline = run_query(
            conn,
            """
            SELECT arquivo,
                   AVG(epoch(CAST(fim AS TIMESTAMP)) - epoch(CAST(inicio AS TIMESTAMP))) AS duracao_media
            FROM fact_pipeline_log
            GROUP BY arquivo
            """,
        )
        st.dataframe(baseline, use_container_width=True)

    st.markdown("#### sp_coverage_pytest")
    coverage = run_query(conn, "SELECT * FROM fact_test_coverage")
    if coverage.empty:
        st.info("sp_coverage_pytest vazio: gere o HTML de cobertura para carregar dados (pytest --cov=src --cov-report=html:log/coverage_html).")
    st.dataframe(coverage, use_container_width=True)

    st.markdown("#### sp_coverage_tendencia")
    if not coverage.empty and {"captured_at", "coverage_pct"}.issubset(set(coverage.columns)):
        trend = coverage.copy()
        fig = px.line(trend, x="captured_at", y="coverage_pct", markers=True)
        st.plotly_chart(fig, use_container_width=True)

    render_component_ia_panel(
        st=st,
        conn=conn,
        component_id="sp_gantt_execucao",
        base_context={
            "manifest_updated_at": updated_at,
            "sample_logs": logs.head(30).to_dict("records"),
        },
        tab_id=TAB_ID,
        key_suffix="pipeline",
    )
