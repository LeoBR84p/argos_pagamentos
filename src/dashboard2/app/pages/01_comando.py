from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard2.app.data_access import ensemble_risk_expr, format_brl, render_component_ia_panel, run_query
from config import END_SCORE, START_SCORE


TAB_ID = "tab_comando"


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza visão executiva de comando."""
    st.subheader("Aba Comando")
    risk_expr = ensemble_risk_expr(conn)
    start_fmt = datetime.strptime(START_SCORE, "%Y-%m-%d").strftime("%d/%m/%y")
    end_fmt = datetime.strptime(END_SCORE, "%Y-%m-%d").strftime("%d/%m/%y")

    st.markdown("#### cmd_chart_tendencia_temporal")
    trend = run_query(
        conn,
        f"""
        SELECT CAST(data_lancto AS DATE) AS data_lancto,
               COUNT(*) AS total_pagamentos,
               SUM(COALESCE(mont_mi,0)) AS valor_total
        FROM fact_pagamentos
        WHERE CAST(data_lancto AS DATE) BETWEEN CAST('{START_SCORE}' AS DATE) AND CAST('{END_SCORE}' AS DATE)
        GROUP BY 1
        ORDER BY 1
        """,
    )
    if not trend.empty:
        trend["data_lancto"] = pd.to_datetime(trend["data_lancto"], errors="coerce").dt.date
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(
            go.Scatter(
                x=trend["data_lancto"],
                y=trend["total_pagamentos"],
                mode="lines+markers",
                name="total_pagamentos",
            ),
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=trend["data_lancto"],
                y=trend["valor_total"],
                mode="lines+markers",
                name="valor_total",
            ),
            secondary_y=True,
        )
        fig.update_xaxes(title="data_lancto", tickformat="%d/%m/%y")
        fig.update_yaxes(title_text="total_pagamentos", secondary_y=False)
        fig.update_yaxes(title_text="valor_total", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### cmd_heatmap_temporal")
    heat = run_query(
        conn,
        f"""
        SELECT CAST(data_lancto AS DATE) AS data_lancto
        FROM fact_pagamentos
        WHERE CAST(data_lancto AS DATE) BETWEEN CAST('{START_SCORE}' AS DATE) AND CAST('{END_SCORE}' AS DATE)
        """,
    )
    if not heat.empty and "data_lancto" in heat.columns:
        hdf = heat.copy()
        hdf["data_lancto"] = pd.to_datetime(hdf["data_lancto"], errors="coerce")
        hdf = hdf[hdf["data_lancto"].notna()].copy()
        if not hdf.empty:
            iso = hdf["data_lancto"].dt.isocalendar()
            hdf["semana"] = iso.week.astype("int32")
            hdf["dia da semana"] = hdf["data_lancto"].dt.day_name()
            agg = hdf.groupby(["semana", "dia da semana"], dropna=False).size().reset_index(name="soma da quantidade")
            if not agg.empty:
                fig_hm = px.density_heatmap(agg, x="semana", y="dia da semana", z="soma da quantidade", histfunc="sum")
                fig_hm.update_layout(title="Concentração semanal:")
                fig_hm.update_xaxes(title="semana")
                fig_hm.update_yaxes(title="dia da semana")
                fig_hm.update_layout(coloraxis_colorbar={"title": "soma da quantidade"})
                st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown("#### cmd_rank_unidades")
    by_unit = run_query(
        conn,
        f"""
        SELECT area_depto AS "Área/Depto", SUM(COALESCE(mont_mi,0)) AS mont_mi
        FROM fact_pagamentos
        WHERE CAST(data_lancto AS DATE) BETWEEN CAST('{START_SCORE}' AS DATE) AND CAST('{END_SCORE}' AS DATE)
        GROUP BY area_depto
        ORDER BY mont_mi DESC
        LIMIT 20
        """,
    )
    if not by_unit.empty and "mont_mi" in by_unit.columns:
        by_unit["Valor em R$MM"] = pd.to_numeric(by_unit["mont_mi"], errors="coerce").fillna(0.0).div(1_000_000.0).map(
            lambda v: f"R$ {format_brl(v)}"
        )
        by_unit = by_unit.drop(columns=["mont_mi"])
    st.dataframe(by_unit, use_container_width=True)

    st.markdown("#### cmd_rank_destinos")
    by_dest = run_query(
        conn,
        f"""
        SELECT
          p.destino,
          COALESCE(MAX(b.nome), '') AS nome,
          SUM(COALESCE(p.mont_mi,0)) AS mont_mi
        FROM fact_pagamentos p
        LEFT JOIN dim_destino_bp b ON CAST(p.destino AS VARCHAR) = CAST(b.destino AS VARCHAR)
        WHERE CAST(p.data_lancto AS DATE) BETWEEN CAST('{START_SCORE}' AS DATE) AND CAST('{END_SCORE}' AS DATE)
        GROUP BY p.destino
        ORDER BY mont_mi DESC
        LIMIT 20
        """,
    )
    if not by_dest.empty and "mont_mi" in by_dest.columns:
        by_dest["Valor em R$MM"] = pd.to_numeric(by_dest["mont_mi"], errors="coerce").fillna(0.0).div(1_000_000.0).map(
            lambda v: f"R$ {format_brl(v)}"
        )
        by_dest = by_dest.drop(columns=["mont_mi"])
    st.dataframe(by_dest, use_container_width=True)

    st.markdown("#### cmd_rank_no_doc")
    by_doc = run_query(
        conn,
                f"""
                WITH ens AS (
                    SELECT
                        CAST(no_doc AS VARCHAR) AS no_doc,
                        MAX({risk_expr}) AS score_r_pct,
                        SUM(COALESCE(valor_ponderado_risco,0)) AS valor_ponderado_risco,
                        MAX(COALESCE(n_grupos_sinalizado,0)) AS n_grupos_sinalizado
                    FROM fact_ensemble
                    GROUP BY CAST(no_doc AS VARCHAR)
                ),
                pag AS (
                    SELECT
                        CAST(no_doc AS VARCHAR) AS no_doc,
                        MAX(area_depto) AS area_depto,
                        MAX(destino) AS destino,
                        SUM(COALESCE(mont_mi,0)) AS mont_mi
                    FROM fact_pagamentos
                    WHERE CAST(data_lancto AS DATE) BETWEEN CAST('{START_SCORE}' AS DATE) AND CAST('{END_SCORE}' AS DATE)
                    GROUP BY CAST(no_doc AS VARCHAR)
                )
                SELECT
                    p.no_doc,
                    p.area_depto,
                    p.destino,
                    COALESCE(MAX(b.nome), '') AS nome,
                    p.mont_mi,
                    COALESCE(e.n_grupos_sinalizado,0) AS n_grupos_sinalizado,
                    COALESCE(e.score_r_pct,0) AS score_r_pct,
                    COALESCE(e.valor_ponderado_risco,0) AS valor_ponderado_risco
                FROM pag p
                LEFT JOIN ens e ON p.no_doc = e.no_doc
                LEFT JOIN dim_destino_bp b ON CAST(p.destino AS VARCHAR) = CAST(b.destino AS VARCHAR)
                GROUP BY p.no_doc, p.area_depto, p.destino, p.mont_mi, e.n_grupos_sinalizado, e.score_r_pct, e.valor_ponderado_risco
        ORDER BY score_r_pct DESC, valor_ponderado_risco DESC
        LIMIT 20
                """,
    )
    if not by_doc.empty and "mont_mi" in by_doc.columns:
        by_doc = by_doc.rename(columns={"mont_mi": "Valor em R$"})
        by_doc["Valor em R$"] = pd.to_numeric(by_doc["Valor em R$"], errors="coerce").fillna(0.0).map(
            lambda v: f"R$ {format_brl(v)}"
        )
    st.dataframe(by_doc, use_container_width=True)

    st.caption(f"Período de referência do comando: {start_fmt} a {end_fmt}")

    render_component_ia_panel(
        st=st,
        conn=conn,
        component_id="cmd_rank_no_doc",
        base_context={"top_rows": by_doc.head(20).to_dict("records")},
        tab_id=TAB_ID,
        key_suffix="comando",
    )
