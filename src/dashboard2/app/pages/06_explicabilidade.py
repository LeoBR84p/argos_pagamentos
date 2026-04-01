from __future__ import annotations

from typing import Any

import pandas as pd

from dashboard2.app.data_access import parse_embedding_distances, run_query


TAB_ID = "tab_explicabilidade"


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza camada de explicabilidade e contexto de regras acionadas."""
    st.subheader("Aba Explicabilidade")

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
        """
        SELECT no_doc, area_depto, destino, mont_mi, lower_bound, upper_bound, n_grupos_sinalizado
        FROM fact_ensemble
        ORDER BY score_r_pct DESC NULLS LAST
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
