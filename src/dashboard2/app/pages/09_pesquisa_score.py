from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px

from dashboard2.app.data_access import ensemble_risk_expr, parse_embedding_distances, run_query, run_query_params


TAB_ID = "tab_pesquisa_score"


def render(st: Any, conn: Any) -> None:
    """Renderiza pesquisa ad-hoc com filtros avançados sobre score e ensemble."""
    st.subheader("Aba Pesquisa e Score")
    risk_expr = ensemble_risk_expr(conn)

    st.markdown("#### ps_busca")
    no_doc = st.text_input("ps_busca - no_doc")
    destino = st.text_input("ps_busca - destino")
    emp = st.text_input("ps_busca - emp")
    area = st.text_input("ps_busca - area_depto")
    tipo_doc = st.text_input("ps_filtros_avancados - tipo_doc")
    data_ini = st.text_input("ps_filtros_avancados - data inicial (YYYY-MM-DD)")
    data_fim = st.text_input("ps_filtros_avancados - data final (YYYY-MM-DD)")
    st.markdown("#### ps_filtros_avancados")
    mont_min, mont_max = st.slider("Faixa mont_mi", min_value=0.0, max_value=1_000_000_000.0, value=(0.0, 1_000_000_000.0), step=10_000.0)
    score_min = st.slider("Faixa mínima de score_r_pct", min_value=0.0, max_value=100.0, value=0.0, step=0.5)

    where = [f"{risk_expr} >= {float(score_min)}", f"COALESCE(mont_mi,0) BETWEEN {float(mont_min)} AND {float(mont_max)}"]
    params: list[Any] = []
    if no_doc.strip():
        where.append("CAST(no_doc AS VARCHAR) LIKE ?")
        params.append(f"%{no_doc.strip()}%")
    if destino.strip():
        where.append("CAST(destino AS VARCHAR) LIKE ?")
        params.append(f"%{destino.strip()}%")
    if emp.strip():
        where.append("CAST(emp AS VARCHAR) LIKE ?")
        params.append(f"%{emp.strip()}%")
    if area.strip():
        where.append("CAST(area_depto AS VARCHAR) LIKE ?")
        params.append(f"%{area.strip()}%")
    if tipo_doc.strip():
        where.append("CAST(tipo_doc AS VARCHAR) LIKE ?")
        params.append(f"%{tipo_doc.strip()}%")
    if data_ini.strip():
        where.append("CAST(data_lancto AS DATE) >= CAST(? AS DATE)")
        params.append(data_ini.strip())
    if data_fim.strip():
        where.append("CAST(data_lancto AS DATE) <= CAST(? AS DATE)")
        params.append(data_fim.strip())

    query = "SELECT * FROM fact_ensemble"
    if where:
        query += " WHERE " + " AND ".join(where)
    query += f" ORDER BY {risk_expr} DESC NULLS LAST LIMIT 1000"

    result = run_query_params(conn, query, params)
    st.markdown("#### ps_resultado_busca")
    st.dataframe(result, use_container_width=True)

    st.markdown("#### ps_detalhe_registro")
    if not result.empty and "no_doc" in result.columns:
        docs = result["no_doc"].astype(str).dropna().unique().tolist()
        sel_doc = st.selectbox("Selecionar no_doc para detalhe", options=docs)
        detalhe = run_query_params(
            conn,
            f"""
            SELECT *
            FROM fact_ensemble
            WHERE CAST(no_doc AS VARCHAR) = ?
            ORDER BY {risk_expr} DESC NULLS LAST
            """,
            [str(sel_doc)],
        )
        st.dataframe(detalhe, use_container_width=True)

        st.markdown("#### ps_contexto_ruler")
        ruler = run_query(conn, "SELECT arquivo, feature, payload_json FROM ref_ruler_scaler ORDER BY arquivo, feature LIMIT 400")
        st.dataframe(ruler, use_container_width=True)

        st.markdown("#### ps_embedding_distancia")
        ia_row = run_query_params(
            conn,
            """
            SELECT no_doc, unidade, destino, embedding_context_json
            FROM fact_ia
            WHERE CAST(no_doc AS VARCHAR) = ?
            LIMIT 1
            """,
            [str(sel_doc)],
        )
        emb = _embedding_radar_from_ia(ia_row)
        if not emb.empty:
            fig = px.line_polar(emb, r="distancia", theta="eixo", line_close=True)
            st.plotly_chart(fig, use_container_width=True)


def _embedding_radar_from_ia(df: pd.DataFrame) -> pd.DataFrame:
    """Extrai distâncias de embedding para mini radar na pesquisa."""
    parsed = parse_embedding_distances(df)
    if parsed.empty:
        return pd.DataFrame(columns=["eixo", "distancia"])
    row = parsed.iloc[0]
    axes = [
        "area_depto_ik",
        "area_depto_autoencoder",
        "area_depto_tcnautoencoder",
        "destino_ik",
        "destino_autoencoder",
        "destino_tcnautoencoder",
    ]
    return pd.DataFrame({"eixo": axes, "distancia": [float(row.get(axis, 0.0)) for axis in axes]})
