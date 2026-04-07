from __future__ import annotations

from typing import Any

import pandas as pd

from dashboard2.app.data_access import render_component_ia_panel, run_query


TAB_ID = "tab_drift_estabilidade"


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza monitoramento de drift e estabilidade."""
    st.subheader("Aba Drift e Estabilidade")

    drift = run_query(conn, "SELECT * FROM fact_drift ORDER BY timestamp DESC LIMIT 2000")
    if drift.empty:
        st.info("Sem dados de drift no log monitorado.")
        return

    psi_ks_available = (
        ("psi" in drift.columns and pd.to_numeric(drift["psi"], errors="coerce").notna().any())
        or ("ks" in drift.columns and pd.to_numeric(drift["ks"], errors="coerce").notna().any())
    )
    if not psi_ks_available:
        periods = run_query(
            conn,
            """
            SELECT COUNT(DISTINCT date_trunc('month', data_lancto)) AS qtd_periodos
            FROM fact_ensemble
            WHERE data_lancto IS NOT NULL
            """,
        )
        qtd_periodos = int(periods.iloc[0]["qtd_periodos"]) if not periods.empty else 0
        st.info(
            f"PSI/KS indisponíveis no momento (períodos distintos com data_lancto: {qtd_periodos}). "
            "São necessários ao menos 2 períodos para cálculo comparativo."
        )

    agg = pd.DataFrame()
    st.markdown("#### de_psi_por_feature")
    if "feature" in drift.columns and "psi" in drift.columns:
        agg = run_query(
            conn,
            """
            SELECT feature,
                   AVG(COALESCE(psi,0)) AS psi_medio,
                   MAX(COALESCE(period_ref,'')) AS period_ref,
                   MAX(COALESCE(period_cmp,'')) AS period_cmp
            FROM fact_drift
            GROUP BY feature
            ORDER BY psi_medio DESC
            LIMIT 30
            """,
        )
        fig = px.bar(agg, x="feature", y="psi_medio")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### de_ks_por_feature")
    if "feature" in drift.columns and "ks" in drift.columns:
        ks = run_query(conn, "SELECT feature, AVG(COALESCE(ks,0)) AS ks_medio FROM fact_drift GROUP BY feature ORDER BY ks_medio DESC LIMIT 30")
        if not ks.empty:
            fig_ks = px.bar(ks, x="feature", y="ks_medio")
            st.plotly_chart(fig_ks, use_container_width=True)

    st.markdown("#### de_drift_temporal")
    if "timestamp" in drift.columns and "psi" in drift.columns:
        temporal = run_query(
            conn,
            """
            SELECT CAST(timestamp AS VARCHAR) AS timestamp, AVG(COALESCE(psi,0)) AS psi_medio
            FROM fact_drift
            GROUP BY CAST(timestamp AS VARCHAR)
            ORDER BY CAST(timestamp AS VARCHAR)
            """,
        )
        if not temporal.empty:
            fig_t = px.line(temporal, x="timestamp", y="psi_medio", markers=True)
            st.plotly_chart(fig_t, use_container_width=True)

    st.markdown("#### de_taxa_modelo_temporal")
    model_rate = run_query(
        conn,
        """
        SELECT date_trunc('month', data_lancto) AS periodo, modelo,
               AVG(COALESCE(flag_atipico,0)) * 100.0 AS taxa_sinalizacao_pct
        FROM fact_scores_modelos
        GROUP BY 1,2
        ORDER BY 1,2
        """,
    )
    if not model_rate.empty:
        fig_m = px.line(model_rate, x="periodo", y="taxa_sinalizacao_pct", color="modelo", markers=True)
        st.plotly_chart(fig_m, use_container_width=True)

    st.markdown("#### de_radar_periodos")
    if "periodo" in model_rate.columns and not model_rate.empty:
        period_values = [str(v) for v in model_rate["periodo"].dropna().astype(str).unique().tolist()]
        if len(period_values) >= 2:
            p1 = st.selectbox("Período A", options=period_values, key="de_periodo_a")
            p2 = st.selectbox("Período B", options=period_values, index=min(1, len(period_values) - 1), key="de_periodo_b")
            a = model_rate[model_rate["periodo"].astype(str) == str(p1)].groupby("modelo", dropna=False)["taxa_sinalizacao_pct"].mean().reset_index(name="valor")
            b = model_rate[model_rate["periodo"].astype(str) == str(p2)].groupby("modelo", dropna=False)["taxa_sinalizacao_pct"].mean().reset_index(name="valor")
            a["periodo"] = str(p1)
            b["periodo"] = str(p2)
            radar = pd.concat([a, b], ignore_index=True)
            if not radar.empty:
                fig_r = px.line_polar(radar, r="valor", theta="modelo", color="periodo", line_close=True)
                st.plotly_chart(fig_r, use_container_width=True)

    st.markdown("#### de_referencia_treino")
    ref = run_query(conn, "SELECT arquivo, feature, payload_json FROM ref_ruler_scaler ORDER BY arquivo, feature LIMIT 500")
    st.dataframe(ref, use_container_width=True)

    st.markdown("#### de_alertas_estabilidade")
    st.dataframe(drift.head(100), use_container_width=True)

    render_component_ia_panel(
        st=st,
        conn=conn,
        available_components={
            "de_psi_por_feature": {"psi_summary": agg.head(20).to_dict("records") if not agg.empty else []},
            "de_ks_por_feature": {},
            "de_drift_temporal": {},
            "de_taxa_modelo_temporal": {"model_rate": model_rate.head(30).to_dict("records") if not model_rate.empty else []},
            "de_alertas_estabilidade": {"drift_sample": drift.head(60).to_dict("records") if not drift.empty else []},
        },
        tab_id=TAB_ID,
        key_suffix="drift",
    )
