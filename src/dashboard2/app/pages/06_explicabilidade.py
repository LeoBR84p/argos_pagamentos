from __future__ import annotations

from typing import Any

import pandas as pd

from dashboard2.app.data_access import ensemble_risk_expr, parse_embedding_distances, render_component_ia_panel, run_query, run_query_params


TAB_ID = "tab_explicabilidade"


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza camada de explicabilidade e contexto de regras acionadas."""
    st.subheader("Aba Explicabilidade")
    risk_expr = ensemble_risk_expr(conn)

    st.markdown("#### ex_contrib_features")
    shap = run_query(
        conn,
        """
        SELECT no_doc, modelo, atipico_degree
        FROM fact_scores_modelos
        WHERE atipico_degree IS NOT NULL
        ORDER BY atipico_degree DESC
        LIMIT 300
        """,
    )
    st.dataframe(shap, use_container_width=True)

    st.markdown("#### ex_desvio_referencia")
    ruler = run_query(conn, "SELECT * FROM ref_ruler_scaler ORDER BY arquivo, feature")
    st.dataframe(ruler, use_container_width=True)

    st.markdown("#### ex_regras_acionadas")
    rules = run_query(
        conn,
        f"""
        SELECT no_doc, area_depto, destino, mont_mi, lower_bound, upper_bound, n_grupos_sinalizado
        FROM fact_ensemble
        ORDER BY {risk_expr} DESC NULLS LAST
        LIMIT 300
        """,
    )
    st.dataframe(rules, use_container_width=True)

    st.markdown("#### ex_radar_embedding")
    emb = _load_embedding_distances(conn)
    if not emb.empty:
        selected = st.selectbox("Selecionar no_doc (embedding)", options=emb["no_doc"].astype(str).tolist(), key="ex_embedding_doc")
        case = emb.loc[emb["no_doc"].astype(str) == str(selected)].head(1)
        if not case.empty:
            radar_data = _to_radar_frame(case.iloc[0])
            fig_radar = px.line_polar(radar_data, r="distancia", theta="eixo", line_close=True)
            st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("#### ex_scatter_embedding_2d")
    if not emb.empty:
        scatter = _embedding_2d_proxy(emb)
        fig = px.scatter(scatter, x="x", y="y", color="area_depto", hover_data=["no_doc", "destino"])
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### ex_texto_explicacao")
    if not rules.empty:
        top = rules.head(1).iloc[0]
        text = (
            f"no_doc={top.get('no_doc','')} em area={top.get('area_depto','')} destino={top.get('destino','')}. "
            f"Montante={top.get('mont_mi','')}; limites IQR=[{top.get('lower_bound','')}, {top.get('upper_bound','')}]. "
            f"Consenso por grupos={top.get('n_grupos_sinalizado','')}"
        )
        st.text_area("Narrativa de auditoria", value=text, height=120)

    st.markdown("#### ex_evidencias_por_caso")
    candidate_docs = run_query(
        conn,
        """
        SELECT DISTINCT CAST(no_doc AS VARCHAR) AS no_doc
        FROM fact_ensemble
        WHERE no_doc IS NOT NULL
        ORDER BY no_doc
        LIMIT 1000
        """,
    )
    if not candidate_docs.empty:
        doc_options = candidate_docs["no_doc"].astype(str).tolist()
        selected_doc = st.selectbox("Selecionar no_doc para explicação detalhada", options=doc_options, key="ex_doc_detalhe")

        evid = run_query_params(
            conn,
            """
            SELECT modelo,
                   MAX(COALESCE(flag_atipico,0)) AS flag_atipico,
                   AVG(COALESCE(atipico_degree,0)) AS atipico_degree
            FROM fact_scores_modelos
            WHERE CAST(no_doc AS VARCHAR) = ?
            GROUP BY modelo
            ORDER BY flag_atipico DESC, atipico_degree DESC
            """,
            [str(selected_doc)],
        )
        if not evid.empty:
            evid["evidencia"] = pd.to_numeric(evid["atipico_degree"], errors="coerce").fillna(0.0)
            evid.loc[pd.to_numeric(evid["flag_atipico"], errors="coerce").fillna(0).eq(1), "evidencia"] += 1.0
            fig_ev = px.bar(evid, x="modelo", y="evidencia", color="flag_atipico")
            st.plotly_chart(fig_ev, use_container_width=True)
            st.dataframe(evid, use_container_width=True)

        cf = run_query_params(
            conn,
            f"""
            SELECT
                CAST(no_doc AS VARCHAR) AS no_doc,
                COALESCE(mont_mi,0) AS mont_mi,
                COALESCE(lower_bound,0) AS lower_bound,
                COALESCE(upper_bound,0) AS upper_bound,
                {risk_expr} AS score_r_pct
            FROM fact_ensemble
            WHERE CAST(no_doc AS VARCHAR) = ?
            LIMIT 1
            """,
            [str(selected_doc)],
        )
        if not cf.empty:
            row_cf = cf.iloc[0]
            mont = float(pd.to_numeric(row_cf.get("mont_mi", 0), errors="coerce") or 0.0)
            low = float(pd.to_numeric(row_cf.get("lower_bound", 0), errors="coerce") or 0.0)
            up = float(pd.to_numeric(row_cf.get("upper_bound", 0), errors="coerce") or 0.0)
            dist_low = max(0.0, low - mont)
            dist_up = max(0.0, mont - up)
            cf_frame = pd.DataFrame(
                {
                    "cenario": ["valor_atual", "limite_inferior", "limite_superior", "desvio_para_baixo", "desvio_para_cima"],
                    "valor": [mont, low, up, dist_low, dist_up],
                }
            )
            fig_cf = px.bar(cf_frame, x="cenario", y="valor")
            st.plotly_chart(fig_cf, use_container_width=True)
            st.dataframe(cf_frame, use_container_width=True)

    render_component_ia_panel(
        st=st,
        conn=conn,
        component_id="ex_radar_embedding",
        base_context={
            "embedding_sample": emb.head(30).to_dict("records") if not emb.empty else [],
            "rules_sample": rules.head(20).to_dict("records") if not rules.empty else [],
        },
        tab_id=TAB_ID,
        key_suffix="explicabilidade",
    )


def _load_embedding_distances(conn: Any) -> pd.DataFrame:
    """Extrai distâncias de embedding de fact_ia para uso em radar e scatter."""
    base = run_query(conn, "SELECT no_doc, unidade, destino, embedding_context_json FROM fact_ia LIMIT 1000")
    return parse_embedding_distances(base)


def _to_radar_frame(row: pd.Series) -> pd.DataFrame:
    """Converte registro em shape para radar de 6 eixos de embedding."""
    axes = [
        "area_depto_ik",
        "area_depto_autoencoder",
        "area_depto_tcnautoencoder",
        "destino_ik",
        "destino_autoencoder",
        "destino_tcnautoencoder",
    ]
    return pd.DataFrame({"eixo": axes, "distancia": [float(row.get(a, 0.0)) for a in axes]})


def _embedding_2d_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """Gera projeção 2D determinística (proxy) a partir das 6 distâncias de embedding."""
    out = df.copy()
    out["x"] = (
        out["area_depto_ik"] + out["area_depto_autoencoder"] + out["area_depto_tcnautoencoder"]
    ) / 3.0
    out["y"] = (
        out["destino_ik"] + out["destino_autoencoder"] + out["destino_tcnautoencoder"]
    ) / 3.0
    return out
