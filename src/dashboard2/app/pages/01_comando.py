from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard2.app.data_access import format_brl, render_component_ia_panel, run_query
from config import END_SCORE, START_SCORE


TAB_ID = "tab_comando"

SECTION_META: dict[str, dict[str, str]] = {
    "cmd_chart_tendencia_temporal": {
        "title": "Tendência da série temporal",
        "tooltip": (
            "Série temporal com duplo eixo: quantidade de pagamentos por dia e valor total diário. "
            "Use para identificar picos de volume/valor fora do padrão e cruzar com ranking de no_doc."
        ),
    },
    "cmd_heatmap_temporal": {
        "title": "Heatmap semanal",
        "tooltip": (
            "Concentração por semana ISO e dia da semana. "
            "Células quentes em fins de semana/feriados podem indicar comportamento incomum."
        ),
    },
    "cmd_rank_unidades": {
        "title": "Top 20 maiores pagadores",
        "tooltip": (
            "Ranking das 20 unidades com maior montante de saída no período. "
            "Unidades do topo concentram risco operacional por volume."
        ),
    },
    "cmd_rank_destinos": {
        "title": "Top 20 maiores destinos",
        "tooltip": (
            "Ranking dos 20 destinos com maior montante recebido, com nome cadastral quando disponível. "
            "Destinos no topo devem ter cadastro completo e monitoramento reforçado."
        ),
    },
    "cmd_rank_no_doc": {
        "title": "Top situações atípicas",
        "tooltip": (
            "Lista priorizada de no_doc com mesmo critério de consenso por grupos, exibindo no_doc, unidade, "
            "nome do destino e n_modelos_sinalizado para triagem rápida."
        ),
    },
}


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza visão executiva de comando."""
    st.subheader("Aba Comando")
    start_fmt = datetime.strptime(START_SCORE, "%Y-%m-%d").strftime("%d/%m/%y")
    end_fmt = datetime.strptime(END_SCORE, "%Y-%m-%d").strftime("%d/%m/%y")

    _render_section_title(st, "cmd_chart_tendencia_temporal")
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

    _render_section_title(st, "cmd_heatmap_temporal")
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

    _render_section_title(st, "cmd_rank_unidades")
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

    _render_section_title(st, "cmd_rank_destinos")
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

    _render_section_title(st, "cmd_rank_no_doc")
    by_doc = run_query(
        conn,
        """
        WITH top_docs AS (
            SELECT
                i.no_doc,
                i.unidade,
                i.destino,
                COALESCE(i.n_modelos_sinalizado, 0) AS n_modelos_sinalizado,
                COALESCE(e.n_grupos_sinalizado, 0) AS n_grupos_sinalizado
            FROM fact_ia i
            LEFT JOIN fact_ensemble e ON CAST(i.no_doc AS VARCHAR) = CAST(e.no_doc AS VARCHAR)
            ORDER BY COALESCE(e.n_grupos_sinalizado, 0) DESC
            LIMIT 20
        ),
        doc_montante AS (
            SELECT
                CAST(no_doc AS VARCHAR) AS no_doc,
                SUM(COALESCE(mont_mi, 0)) AS mont_mi
            FROM fact_pagamentos
            GROUP BY CAST(no_doc AS VARCHAR)
        )
        SELECT
            t.no_doc,
            t.unidade,
            COALESCE(MAX(b.nome), '') AS nome,
            t.n_modelos_sinalizado,
            COALESCE(m.mont_mi, 0) AS mont_mi
        FROM top_docs t
        LEFT JOIN dim_destino_bp b ON CAST(t.destino AS VARCHAR) = CAST(b.destino AS VARCHAR)
        LEFT JOIN doc_montante m ON CAST(t.no_doc AS VARCHAR) = m.no_doc
        GROUP BY t.no_doc, t.unidade, t.n_modelos_sinalizado, t.n_grupos_sinalizado, m.mont_mi
        ORDER BY t.n_grupos_sinalizado DESC, t.no_doc
        """,
    )
    st.dataframe(by_doc, use_container_width=True)

    st.caption(f"Período de referência do comando: {start_fmt} a {end_fmt}")

    render_component_ia_panel(
        st=st,
        conn=conn,
        available_components={
            "cmd_chart_tendencia_temporal": {"trend_data": trend.head(20).to_dict("records") if not trend.empty else []},
            "cmd_heatmap_temporal": {},
            "cmd_rank_unidades": {"units_data": by_unit.head(20).to_dict("records") if not by_unit.empty else []},
            "cmd_rank_destinos": {"destinos_data": by_dest.head(20).to_dict("records") if not by_dest.empty else []},
            "cmd_rank_no_doc": {"top_rows": by_doc.head(20).to_dict("records") if not by_doc.empty else []},
        },
        tab_id=TAB_ID,
        key_suffix="comando",
    )


def _render_section_title(st: Any, section_id: str) -> None:
    """Renderiza título de seção com tooltip e fallback para versões antigas do Streamlit."""
    meta = SECTION_META[section_id]
    try:
        st.subheader(meta["title"], help=meta["tooltip"])
    except TypeError:
        st.subheader(meta["title"])
        st.caption(meta["tooltip"])
