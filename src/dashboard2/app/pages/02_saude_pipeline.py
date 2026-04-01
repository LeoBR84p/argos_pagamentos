from __future__ import annotations

from datetime import datetime
from typing import Any

from dashboard2.app.data_access import run_query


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
    st.dataframe(coverage, use_container_width=True)

    st.markdown("#### sp_coverage_tendencia")
    if not coverage.empty and {"captured_at", "coverage_pct"}.issubset(set(coverage.columns)):
        trend = coverage.copy()
        fig = px.line(trend, x="captured_at", y="coverage_pct", markers=True)
        st.plotly_chart(fig, use_container_width=True)
