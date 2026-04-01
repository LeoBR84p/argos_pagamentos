from __future__ import annotations

from typing import Any

import pandas as pd

from dashboard2.app.data_access import run_query


TAB_ID = "tab_risco_financeiro"


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza visão de impacto financeiro por score de risco."""
    st.subheader("Aba Risco Financeiro")

    risk = run_query(
        conn,
        """
        SELECT no_doc,
               MAX(COALESCE(score_r_pct,0)) AS score_r_pct,
               SUM(COALESCE(mont_mi,0)) AS mont_mi,
               SUM(COALESCE(valor_ponderado_risco,0)) AS valor_ponderado_risco
        FROM fact_ensemble
        GROUP BY no_doc
        ORDER BY valor_ponderado_risco DESC
        LIMIT 500
        """,
    )
    if risk.empty:
        st.info("Sem dados de risco financeiro.")
        return

    st.markdown("#### rf_waterfall_impacto")
    by_period = run_query(
        conn,
        """
        SELECT date_trunc('month', data_lancto) AS periodo,
               SUM(COALESCE(valor_ponderado_risco,0)) AS valor_ponderado_risco
        FROM fact_ensemble
        GROUP BY 1
        ORDER BY 1
        """,
    )
    if not by_period.empty:
        fig_w = px.bar(by_period, x="periodo", y="valor_ponderado_risco")
        st.plotly_chart(fig_w, use_container_width=True)

    st.markdown("#### rf_pareto_destinos")
    pareto_dest = run_query(
        conn,
        """
        SELECT destino, SUM(COALESCE(valor_ponderado_risco,0)) AS valor_ponderado_risco
        FROM fact_ensemble
        GROUP BY destino
        ORDER BY valor_ponderado_risco DESC
        LIMIT 300
        """,
    )
    if not pareto_dest.empty:
        p1 = _pareto_frame(pareto_dest, "valor_ponderado_risco")
        fig_pd = px.bar(p1, x="destino", y="valor_ponderado_risco")
        st.plotly_chart(fig_pd, use_container_width=True)
        st.dataframe(p1.head(30), use_container_width=True)

    st.markdown("#### rf_pareto_no_doc")
    pdoc = _pareto_frame(risk, "valor_ponderado_risco")
    fig_pdoc = px.bar(pdoc.head(100), x="no_doc", y="valor_ponderado_risco")
    st.plotly_chart(fig_pdoc, use_container_width=True)

    st.markdown("#### rf_scatter_risco_valor")
    fig = px.scatter(risk, x="score_r_pct", y="mont_mi", size="valor_ponderado_risco", hover_data=["no_doc"])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### rf_alto_valor_baixo_hist")
    high_low = run_query(
        conn,
        """
        SELECT no_doc, destino, mont_mi, score_r_pct, valor_ponderado_risco,
               e_primeiro, dias_ultimo
        FROM fact_ensemble
        WHERE COALESCE(mont_mi,0) >= (
            SELECT quantile_cont(COALESCE(mont_mi,0), 0.95) FROM fact_ensemble
        )
          AND (COALESCE(e_primeiro,0) = 1 OR COALESCE(dias_ultimo,0) >= 90)
        ORDER BY valor_ponderado_risco DESC
        LIMIT 200
        """,
    )
    st.dataframe(high_low, use_container_width=True)

    st.markdown("#### rf_tabela_criticidade")
    st.dataframe(risk.head(100), use_container_width=True)


def _pareto_frame(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Calcula acumulado e percentual acumulado para visão de Pareto."""
    if df.empty or value_col not in df.columns:
        return df
    out = df.copy()
    out[value_col] = pd.to_numeric(out[value_col], errors="coerce").fillna(0.0)
    out = out.sort_values(value_col, ascending=False).reset_index(drop=True)
    total = max(float(out[value_col].sum()), 1e-9)
    out["acumulado"] = out[value_col].cumsum()
    out["acumulado_pct"] = out["acumulado"] * 100.0 / total
    return out
