from __future__ import annotations

from typing import Any

import pandas as pd

from dashboard2.app.data_access import ensemble_consensus_count_expr, render_component_ia_panel, run_query


TAB_ID = "tab_modelos_ensemble"


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza visão de modelos, consenso e concordância por grupo funcional."""
    st.subheader("Aba Modelos e Ensemble")

    st.markdown("#### me_taxa_sinalizacao")
    scores = run_query(
        conn,
        """
        SELECT s.modelo,
               COALESCE(g.grupo_nome, 'Sem grupo') AS grupo_nome,
               AVG(s.flag_atipico) * 100.0 AS taxa_sinalizacao_pct
        FROM fact_scores_modelos s
        LEFT JOIN dim_grupo_modelo g ON s.modelo = g.modelo
        GROUP BY s.modelo, COALESCE(g.grupo_nome, 'Sem grupo')
        ORDER BY taxa_sinalizacao_pct DESC
        """,
    )
    if not scores.empty:
        fig = px.bar(scores, x="modelo", y="taxa_sinalizacao_pct", color="grupo_nome")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(scores, use_container_width=True)

    st.markdown("#### me_filtro_grupo")
    min_grupos = st.slider("Sinalizado por >= N grupos distintos", min_value=1, max_value=5, value=1, step=1)

    st.markdown("#### me_consenso_curva")
    consensus = run_query(
        conn,
        f"""
        SELECT n_grupos_sinalizado, COUNT(*) AS qtd
        FROM fact_ensemble
        WHERE COALESCE(n_grupos_sinalizado,0) >= {int(min_grupos)}
        GROUP BY n_grupos_sinalizado
        ORDER BY n_grupos_sinalizado
        """,
    )
    if not consensus.empty:
        fig = px.line(consensus, x="n_grupos_sinalizado", y="qtd", markers=True)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### me_heatmap_concordancia_grupo")
    by_doc = run_query(conn, "SELECT no_doc, grupos_detectaram FROM fact_ensemble")
    heat = _jaccard_by_group(by_doc)
    if not heat.empty and "grupo_a" in heat.columns:
        heat_matrix = heat.set_index("grupo_a")
        fig = px.imshow(
            heat_matrix.to_numpy(),
            x=heat_matrix.columns.tolist(),
            y=heat_matrix.index.tolist(),
            aspect="auto",
        )
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(heat, use_container_width=True)

    st.markdown("#### me_upset_modelos")
    inter = _model_intersections(conn, min_grupos=min_grupos)
    if not inter.empty:
        fig = px.bar(inter, x="combinacao_modelos", y="qtd_no_doc")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(inter, use_container_width=True)

    st.markdown("#### me_correlacao_intragrupo")
    corr = _intragroup_correlation(conn)
    st.dataframe(corr, use_container_width=True)

    st.markdown("#### me_wi_pesos")
    wi = _wi_proxy(scores, conn)
    if not wi.empty:
        fig = px.bar(wi, x="modelo", y="wi_proxy")
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(wi, use_container_width=True)

    render_component_ia_panel(
        st=st,
        conn=conn,
        available_components={
            "me_taxa_sinalizacao": {"scores": scores.head(30).to_dict("records") if not scores.empty else []},
            "me_consenso_curva": {"consensus": consensus.head(20).to_dict("records") if not consensus.empty else []},
            "me_heatmap_concordancia_grupo": {"heatmap_rows": heat.head(30).to_dict("records") if not heat.empty else []},
            "me_upset_modelos": {"intersections": inter.head(20).to_dict("records") if not inter.empty else []},
            "me_correlacao_intragrupo": {"correlations": corr.head(20).to_dict("records") if not corr.empty else []},
            "me_wi_pesos": {"wi_proxy_top": wi.head(20).to_dict("records") if not wi.empty else []},
        },
        tab_id=TAB_ID,
        key_suffix="modelos",
    )


def _jaccard_by_group(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula Jaccard entre grupos funcionais com base em grupos_detectaram por no_doc."""
    groups = ["1", "2", "3", "4", "5"]
    docs_by_group: dict[str, set[str]] = {g: set() for g in groups}

    for _, case_row in df.iterrows():
        doc = str(case_row.get("no_doc", ""))
        listed = str(case_row.get("grupos_detectaram", "") or "").split(",")
        listed = [x.strip() for x in listed if x.strip() in groups]
        for g in listed:
            docs_by_group[g].add(doc)

    rows = []
    for g1 in groups:
        row: dict[str, str | float] = {"grupo_a": g1}
        for g2 in groups:
            u = docs_by_group[g1].union(docs_by_group[g2])
            i = docs_by_group[g1].intersection(docs_by_group[g2])
            row[g2] = (len(i) / len(u)) if u else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def _model_intersections(conn: Any, min_grupos: int) -> pd.DataFrame:
    """Calcula combinações de modelos ativos por no_doc (aproximação UpSet)."""
    base = run_query(
        conn,
        f"""
        SELECT no_doc, modelo
        FROM fact_scores_modelos
        WHERE flag_atipico = 1
          AND no_doc IN (
            SELECT DISTINCT no_doc
            FROM fact_ensemble
            WHERE COALESCE(n_grupos_sinalizado,0) >= {int(min_grupos)}
          )
        """,
    )
    if base.empty:
        return pd.DataFrame(columns=["combinacao_modelos", "qtd_no_doc"])

    agg = (
        base.groupby("no_doc", dropna=False)["modelo"]
        .apply(lambda s: " + ".join(sorted({str(v) for v in s if str(v).strip()})))
        .reset_index(name="combinacao_modelos")
    )
    out = agg.groupby("combinacao_modelos", dropna=False).agg(qtd_no_doc=("combinacao_modelos", "size")).reset_index()
    return out.sort_values("qtd_no_doc", ascending=False).head(25).reset_index(drop=True)


def _intragroup_correlation(conn: Any) -> pd.DataFrame:
    """Calcula correlação de votos entre modelos do mesmo grupo funcional."""
    data = run_query(conn, "SELECT no_doc, modelo, flag_atipico FROM fact_scores_modelos")
    groups = run_query(conn, "SELECT modelo, grupo_id FROM dim_grupo_modelo")
    if data.empty or groups.empty:
        return pd.DataFrame(columns=["grupo_id", "modelo_a", "modelo_b", "correlacao"])

    merged = data.merge(groups, on="modelo", how="left")
    rows: list[dict[str, Any]] = []
    for gid, grp in merged.groupby("grupo_id", dropna=False):
        pivot = grp.pivot_table(index="no_doc", columns="modelo", values="flag_atipico", aggfunc="max").fillna(0)
        if pivot.shape[1] < 2:
            continue
        gid_numeric = pd.to_numeric(gid, errors="coerce")
        gid_value = int(gid_numeric) if pd.notna(gid_numeric) else -1
        corr = pivot.corr()
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                corr_value = pd.to_numeric(corr.iloc[i, j], errors="coerce")
                rows.append(
                    {
                        "grupo_id": gid_value,
                        "modelo_a": cols[i],
                        "modelo_b": cols[j],
                        "correlacao": float(corr_value) if pd.notna(corr_value) else 0.0,
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values("correlacao", ascending=False).reset_index(drop=True)


def _wi_proxy(scores: pd.DataFrame, conn: Any) -> pd.DataFrame:
    """Calcula proxy de peso Wi conforme outcome_reader: min(1, pct_k>=2 / taxa_modelo)."""
    if scores.empty:
        return pd.DataFrame(columns=["modelo", "wi_proxy"])

    consensus_expr = ensemble_consensus_count_expr(conn)
    denom_df = run_query(
        conn,
        f"""
        SELECT
          COUNT(DISTINCT CAST(no_doc AS VARCHAR)) AS total_docs,
          COUNT(DISTINCT CASE WHEN {consensus_expr} >= 2 THEN CAST(no_doc AS VARCHAR) END) AS docs_k2
        FROM fact_ensemble
        """,
    )
    total_docs = 0.0
    docs_k2 = 0.0
    if not denom_df.empty:
        total_docs = float(pd.to_numeric(denom_df.iloc[0].get("total_docs", 0), errors="coerce") or 0.0)
        docs_k2 = float(pd.to_numeric(denom_df.iloc[0].get("docs_k2", 0), errors="coerce") or 0.0)

    pct_k_ge_2 = docs_k2 / max(total_docs, 1e-9)

    out = scores.copy()
    taxa_modelo = pd.to_numeric(out["taxa_sinalizacao_pct"], errors="coerce").fillna(0.0) / 100.0
    out["wi_proxy"] = pct_k_ge_2 / taxa_modelo.clip(lower=1e-9)
    out["wi_proxy"] = out["wi_proxy"].clip(upper=1.0)
    return out[["modelo", "wi_proxy"]].sort_values("wi_proxy", ascending=False).reset_index(drop=True)
