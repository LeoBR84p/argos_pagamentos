from __future__ import annotations

from typing import Any

import pandas as pd

from dashboard2.app.data_access import run_query


TAB_ID = "tab_comando"


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza visão executiva de comando."""
    st.subheader("Aba Comando")

    st.markdown("#### cmd_chart_tendencia_temporal")
    trend = run_query(
        conn,
        """
        SELECT date_trunc('month', data_lancto) AS periodo,
               COUNT(*) AS total_pagamentos,
               SUM(COALESCE(valor_ponderado_risco,0)) AS valor_risco
        FROM fact_ensemble
        GROUP BY 1
        ORDER BY 1
        """,
    )
    if not trend.empty:
        fig = px.line(trend, x="periodo", y=["total_pagamentos", "valor_risco"], markers=True)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### cmd_heatmap_temporal")
    heat = run_query(
        conn,
        """
        SELECT data_lancto, COALESCE(score_r_pct,0) AS score_r_pct
        FROM fact_ensemble
        WHERE data_lancto IS NOT NULL
        """,
    )
    if not heat.empty and "data_lancto" in heat.columns:
        hdf = heat.copy()
        hdf["data_lancto"] = pd.to_datetime(hdf["data_lancto"], errors="coerce")
        hdf = hdf[hdf["data_lancto"].notna()].copy()
        if not hdf.empty:
            iso = hdf["data_lancto"].dt.isocalendar()
            hdf["semana"] = iso.week.astype("int32")
            hdf["dia_semana"] = hdf["data_lancto"].dt.day_name()
            agg = hdf.groupby(["semana", "dia_semana"], dropna=False).size().reset_index(name="qtd")
            if not agg.empty:
                fig_hm = px.density_heatmap(agg, x="semana", y="dia_semana", z="qtd", histfunc="sum")
                st.plotly_chart(fig_hm, use_container_width=True)

    st.markdown("#### cmd_rank_unidades")
    by_unit = run_query(
        conn,
        """
        SELECT area_depto, SUM(COALESCE(valor_ponderado_risco,0)) AS valor_ponderado_risco
        FROM fact_ensemble
        GROUP BY area_depto
        ORDER BY valor_ponderado_risco DESC
        LIMIT 20
        """,
    )
    st.dataframe(by_unit, use_container_width=True)

    st.markdown("#### cmd_rank_destinos")
    by_dest = run_query(
        conn,
        """
        SELECT destino, SUM(COALESCE(valor_ponderado_risco,0)) AS valor_ponderado_risco
        FROM fact_ensemble
        GROUP BY destino
        ORDER BY valor_ponderado_risco DESC
        LIMIT 20
        """,
    )
    st.dataframe(by_dest, use_container_width=True)

    st.markdown("#### cmd_rank_no_doc")
    by_doc = run_query(
        conn,
        """
        SELECT no_doc,
               MAX(COALESCE(score_r_pct,0)) AS score_r_pct,
               SUM(COALESCE(valor_ponderado_risco,0)) AS valor_ponderado_risco,
               MAX(COALESCE(n_grupos_sinalizado,0)) AS n_grupos_sinalizado
        FROM fact_ensemble
        GROUP BY no_doc
        ORDER BY score_r_pct DESC, valor_ponderado_risco DESC
        LIMIT 20
        """,
    )
    st.dataframe(by_doc, use_container_width=True)
