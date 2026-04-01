from __future__ import annotations

import importlib
from typing import Any

from dashboard2.app.data_access import connect_dashboard_db, format_brl, run_query


def main() -> None:
    """Inicializa app Streamlit e renderiza as abas temáticas do dashboard2."""
    st = importlib.import_module("streamlit")
    px = importlib.import_module("plotly.express")
    pages = _load_pages()

    st.set_page_config(page_title="Dashboard Pagamentos 2.0", layout="wide", initial_sidebar_state="expanded")
    _apply_theme(st)

    with st.spinner("Preparando base analítica..."):
        conn, _db_path, manifest = connect_dashboard_db(force_rebuild=False)

    try:
        st.title("Dashboard Pagamentos 2.0")
        st.caption("Navegação temática orientada a investigação e decisão." )

        _render_top_kpis(st, conn)

        tabs = st.tabs(
            [
                "Comando",
                "Saúde do Pipeline",
                "Modelos e Ensemble",
                "Risco Financeiro",
                "Drift e Estabilidade",
                "Explicabilidade",
                "IA - Casos no_doc",
                "Qualidade Cadastral",
                "Pesquisa e Score",
                "Exportação e Evidências",
            ]
        )

        with tabs[0]:
            pages["01_comando"].render(st, px, conn)
        with tabs[1]:
            pages["02_saude_pipeline"].render(st, px, conn, manifest)
        with tabs[2]:
            pages["03_modelos_ensemble"].render(st, px, conn)
        with tabs[3]:
            pages["04_risco_financeiro"].render(st, px, conn)
        with tabs[4]:
            pages["05_drift_estabilidade"].render(st, px, conn)
        with tabs[5]:
            pages["06_explicabilidade"].render(st, px, conn)
        with tabs[6]:
            pages["07_ia_casos"].render(st, conn)
        with tabs[7]:
            pages["08_qualidade_cadastral"].render(st, px, conn)
        with tabs[8]:
            pages["09_pesquisa_score"].render(st, conn)
        with tabs[9]:
            pages["10_exportacao"].render(st, conn)
    finally:
        conn.close()


def _render_top_kpis(st: Any, conn: Any) -> None:
    """Renderiza faixa superior com KPIs executivos."""
    df = run_query(
        conn,
        """
        SELECT
          COUNT(*) AS total_pagamentos,
          SUM(COALESCE(mont_mi,0)) AS valor_total,
          SUM(CASE WHEN COALESCE(score_r_pct,0) > 0 THEN 1 ELSE 0 END) AS total_atipicos,
          SUM(COALESCE(valor_ponderado_risco,0)) AS valor_risco,
          AVG(COALESCE(score_r_pct,0)) AS score_medio
        FROM fact_ensemble
        """,
    )
    if df.empty:
        return

    row = df.iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("cmd_kpi_total_pagamentos", f"{int(row['total_pagamentos']):,}".replace(",", "."))
    c2.metric("cmd_kpi_valor_total", f"R$ {format_brl(row['valor_total'])}")
    c3.metric("cmd_kpi_atipicos", f"{int(row['total_atipicos']):,}".replace(",", "."))
    c4.metric("cmd_kpi_valor_risco", f"R$ {format_brl(row['valor_risco'])}")
    c5.metric("cmd_kpi_score_r_medio", f"{float(row['score_medio']):.2f}%")


def _apply_theme(st: Any) -> None:
    """Aplica identidade visual com hierarquia forte e legibilidade."""
    st.markdown(
        """
        <style>
          :root {
            --db2-ink: #1b232d;
            --db2-bg: #f2eee7;
            --db2-card: #fffdf8;
            --db2-line: #d9cdbd;
            --db2-accent: #a12e1f;
          }
          .stApp { background: radial-gradient(circle at 0% 0%, #ecdcc8 0%, transparent 40%), var(--db2-bg); }
          [data-testid='stMetric'] { background: var(--db2-card); border: 1px solid var(--db2-line); border-radius: 10px; padding: 8px; }
          h1, h2, h3 { color: var(--db2-ink); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _load_pages() -> dict[str, Any]:
    """Carrega módulos de páginas numeradas via importlib."""
    names = [
        "01_comando",
        "02_saude_pipeline",
        "03_modelos_ensemble",
        "04_risco_financeiro",
        "05_drift_estabilidade",
        "06_explicabilidade",
        "07_ia_casos",
        "08_qualidade_cadastral",
        "09_pesquisa_score",
        "10_exportacao",
    ]
    return {name: importlib.import_module(f"dashboard2.app.pages.{name}") for name in names}


if __name__ == "__main__":
    main()
