from __future__ import annotations

from typing import Any

import pandas as pd

from dashboard2.app.data_access import ensemble_risk_expr, render_component_ia_panel, run_query


TAB_ID = "tab_risco_financeiro"


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza visão de impacto financeiro por score de risco."""
    st.subheader("Aba Risco Financeiro")
    risk_expr = ensemble_risk_expr(conn)
    risk_value_expr = f"COALESCE(mont_mi,0) * ({risk_expr} / 100.0)"

    risk = run_query(
        conn,
        f"""
        SELECT no_doc,
               MAX({risk_expr}) AS score_r_pct,
               SUM(COALESCE(mont_mi,0)) AS mont_mi,
               SUM({risk_value_expr}) AS valor_ponderado_risco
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
         f"""
        SELECT CAST(data_lancto AS DATE) AS data_lancto,
             SUM({risk_value_expr}) AS valor_ponderado_risco
        FROM fact_ensemble
        WHERE data_lancto IS NOT NULL
        GROUP BY 1
        ORDER BY 1
         """,
    )
    if not by_period.empty:
        fig_w = px.bar(by_period, x="data_lancto", y="valor_ponderado_risco")
        fig_w.update_xaxes(title="data_lancto", tickformat="%d/%m/%y")
        st.plotly_chart(fig_w, use_container_width=True)

    st.markdown("#### rf_pareto_destinos")
    pareto_dest = run_query(
        conn,
        f"""
        SELECT destino, SUM({risk_value_expr}) AS valor_ponderado_risco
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
        f"""
        SELECT no_doc, destino, mont_mi, {risk_expr} AS score_r_pct, {risk_value_expr} AS valor_ponderado_risco,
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
    if high_low.empty:
        high_low = run_query(
            conn,
            f"""
            SELECT no_doc, destino, mont_mi, {risk_expr} AS score_r_pct, {risk_value_expr} AS valor_ponderado_risco,
                   e_primeiro, dias_ultimo
            FROM fact_ensemble
            WHERE COALESCE(mont_mi,0) >= (
                SELECT quantile_cont(COALESCE(mont_mi,0), 0.95) FROM fact_ensemble
            )
            ORDER BY valor_ponderado_risco DESC
            LIMIT 200
            """,
        )
        if not high_low.empty:
            st.info("Filtro histórico estrito sem registros; exibindo alto valor (P95+) sem restrição de histórico.")
    st.dataframe(high_low, use_container_width=True)

    st.markdown("#### rf_tabela_criticidade")
    st.dataframe(risk.head(100), use_container_width=True)

    render_component_ia_panel(
        st=st,
        conn=conn,
        available_components={
            "rf_waterfall_impacto": {"by_period": by_period.head(30).to_dict("records") if not by_period.empty else []},
            "rf_pareto_destinos": {"pareto_destino_top": pareto_dest.head(20).to_dict("records") if not pareto_dest.empty else []},
            "rf_pareto_no_doc": {"pareto_doc": risk.head(30).to_dict("records") if not risk.empty else []},
            "rf_scatter_risco_valor": {"risk_top": risk.head(30).to_dict("records") if not risk.empty else []},
            "rf_alto_valor_baixo_hist": {"high_low": high_low.head(20).to_dict("records") if not high_low.empty else []},
            "rf_tabela_criticidade": {"critical": risk.head(30).to_dict("records") if not risk.empty else []},
        },
        tab_id=TAB_ID,
        key_suffix="risco",
    )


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
