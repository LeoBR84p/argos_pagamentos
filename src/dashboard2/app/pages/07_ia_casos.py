from __future__ import annotations

from typing import Any

from dashboard2.app.data_access import ensemble_risk_expr, render_component_ia_panel, run_query, run_query_params, table_columns


TAB_ID = "tab_ia_casos"


def render(st: Any, conn: Any) -> None:
    """Renderiza investigação de casos no_doc processados pela IA."""
    st.subheader("Aba Análise da IA")
    ens_cols = table_columns(conn, "fact_ensemble")
    risk_expr = ensemble_risk_expr(conn, alias="e")
    n_modelos_expr = "COALESCE(e.n_modelos_sinalizado, i.n_modelos_sinalizado, 0)" if "n_modelos_sinalizado" in ens_cols else "COALESCE(i.n_modelos_sinalizado, 0)"

    st.markdown("#### ia_filtro_grupo")
    min_grupos = st.slider("ia_filtro_grupo - mínimo de grupos", min_value=1, max_value=5, value=1, step=1)

    table = run_query(
        conn,
        f"""
                SELECT i.no_doc,
                             i.unidade,
                             COALESCE(i.score_r_pct, {risk_expr}) AS score_r_pct,
                             {n_modelos_expr} AS n_modelos_sinalizado,
                             e.n_grupos_sinalizado,
                             e.grupos_detectaram,
                             e.valor_ponderado_risco,
                             i.confianca_ia,
                             i.motivo_atipicidade,
                             i.txt_hist_completo,
                             i.txt_hist_padrao,
                             i.txt_referencia,
                             i.txt_cabecalho
                FROM fact_ia i
                LEFT JOIN fact_ensemble e ON CAST(i.no_doc AS VARCHAR) = CAST(e.no_doc AS VARCHAR)
                WHERE CAST(i.no_doc AS VARCHAR) IN (
                    SELECT DISTINCT CAST(no_doc AS VARCHAR)
                    FROM fact_ensemble
                    WHERE COALESCE(n_grupos_sinalizado,0) >= {int(min_grupos)}
                )
                ORDER BY COALESCE(i.score_r_pct, {risk_expr}) DESC NULLS LAST, i.confianca_ia DESC NULLS LAST
        LIMIT 1000
        """,
    )
    if table.empty:
        st.info("Sem dados de casos IA.")
        return

    st.markdown("#### ia_tabela_mestre")
    st.dataframe(
        table[
            [
                "no_doc",
                "unidade",
                "score_r_pct",
                "n_modelos_sinalizado",
                "n_grupos_sinalizado",
                "grupos_detectaram",
                "valor_ponderado_risco",
                "confianca_ia",
                "motivo_atipicidade",
            ]
        ],
        use_container_width=True,
    )

    docs = table["no_doc"].astype(str).tolist()
    if "ia_case_index" not in st.session_state:
        st.session_state["ia_case_index"] = 0

    st.markdown("#### ia_navegacao_caso")
    c_prev, c_next = st.columns(2)
    if c_prev.button("Caso anterior"):
        st.session_state["ia_case_index"] = max(0, int(st.session_state["ia_case_index"]) - 1)
    if c_next.button("Próximo caso"):
        st.session_state["ia_case_index"] = min(len(docs) - 1, int(st.session_state["ia_case_index"]) + 1)

    default_index = int(st.session_state["ia_case_index"])
    selected = st.selectbox("Selecionar no_doc", options=docs, index=default_index)
    st.session_state["ia_case_index"] = docs.index(str(selected)) if docs else 0
    row = table.loc[table["no_doc"].astype(str) == str(selected)].head(1)
    if not row.empty:
        current = row.iloc[0]
        st.markdown("#### ia_dossie_lateral")
        st.write(f"Motivo: {current.get('motivo_atipicidade', '')}")
        st.write(f"Confiança IA: {current.get('confianca_ia', '')}")

        st.markdown("#### ia_textos_pagamento")
        for col in ["txt_hist_completo", "txt_hist_padrao", "txt_referencia", "txt_cabecalho"]:
            val = str(current.get(col, "") or "").strip() or "encontra-se em branco na base"
            st.write(f"- {col}: {val}")

        st.markdown("#### ia_cadastro_destino")
        cadastro = run_query_params(
            conn,
            """
            SELECT d.destino, d.cpf_cnpj, d.termo, d.nome, d.completude_total
            FROM fact_ia i
            LEFT JOIN dim_destino_bp d ON CAST(i.destino AS VARCHAR) = CAST(d.destino AS VARCHAR)
            WHERE CAST(i.no_doc AS VARCHAR) = ?
            LIMIT 1
            """,
            [str(selected)],
        )
        st.dataframe(cadastro, use_container_width=True)

        st.markdown("#### ia_timeline_caso")
        timeline = run_query_params(
            conn,
            f"""
            SELECT data_lancto, mont_mi, {ensemble_risk_expr(conn)} AS score_r_pct, n_grupos_sinalizado
            FROM fact_ensemble
            WHERE CAST(no_doc AS VARCHAR) = ?
            ORDER BY data_lancto
            """,
            [str(selected)],
        )
        st.dataframe(timeline, use_container_width=True)

    st.markdown("#### ia_consulta_ia_caso")
    ia_components: dict[str, dict[str, Any]] = {
        "ia_tabela_mestre": {"tabela_mestre": table[
            ["no_doc", "unidade", "score_r_pct", "n_modelos_sinalizado",
             "n_grupos_sinalizado", "grupos_detectaram", "valor_ponderado_risco",
             "confianca_ia", "motivo_atipicidade"]
        ].head(30).to_dict("records")},
    }
    if not row.empty:
        current = row.iloc[0]
        ia_components["ia_dossie_lateral"] = {
            "no_doc": str(selected),
            "motivo_atipicidade": str(current.get("motivo_atipicidade", "")),
            "confianca_ia": str(current.get("confianca_ia", "")),
        }
        ia_components["ia_textos_pagamento"] = {
            col: str(current.get(col, "") or "").strip() or "em branco"
            for col in ["txt_hist_completo", "txt_hist_padrao", "txt_referencia", "txt_cabecalho"]
        }
        ia_components["ia_cadastro_destino"] = {
            "cadastro": cadastro.head(5).to_dict("records") if not cadastro.empty else [],
        }
        ia_components["ia_timeline_caso"] = {
            "timeline": timeline.head(20).to_dict("records") if not timeline.empty else [],
        }
    render_component_ia_panel(
        st=st,
        conn=conn,
        available_components=ia_components,
        tab_id=TAB_ID,
        key_suffix="ia_casos",
    )
