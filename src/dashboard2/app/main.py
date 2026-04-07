from __future__ import annotations

import importlib
from datetime import datetime
from typing import Any

from dashboard2.app.data_access import connect_dashboard_db, ensemble_risk_expr, format_brl, run_query
from config import END_SCORE, START_SCORE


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
    risk_expr = ensemble_risk_expr(conn)
    start_fmt = datetime.strptime(START_SCORE, "%Y-%m-%d").strftime("%d/%m/%y")
    end_fmt = datetime.strptime(END_SCORE, "%Y-%m-%d").strftime("%d/%m/%y")

    df = run_query(
        conn,
                f"""
                WITH base_periodo AS (
                    SELECT *
                    FROM fact_pagamentos
                    WHERE CAST(data_lancto AS DATE) BETWEEN CAST('{START_SCORE}' AS DATE) AND CAST('{END_SCORE}' AS DATE)
                ),
                docs_atipicos AS (
                    SELECT DISTINCT CAST(no_doc AS VARCHAR) AS no_doc
                    FROM fact_ensemble
                    WHERE {risk_expr} > 0
                ),
                montante_atipico AS (
                    SELECT SUM(doc_montante) AS valor_atipico
                    FROM (
                        SELECT CAST(no_doc AS VARCHAR) AS no_doc, SUM(COALESCE(mont_mi,0)) AS doc_montante
                        FROM fact_pagamentos
                        WHERE CAST(no_doc AS VARCHAR) IN (SELECT no_doc FROM docs_atipicos)
                        GROUP BY CAST(no_doc AS VARCHAR)
                    ) s
                )
                SELECT
                    (SELECT COUNT(*) FROM base_periodo) AS total_pagamentos,
                    (SELECT SUM(COALESCE(mont_mi,0)) FROM base_periodo) AS valor_total,
                    (SELECT COUNT(*) FROM docs_atipicos) AS total_atipicos,
                    (SELECT COALESCE(valor_atipico,0) FROM montante_atipico) AS valor_risco,
                    (SELECT AVG(COALESCE({risk_expr},0)) FROM fact_ensemble) AS score_medio
                """,
    )
    if df.empty:
        return

    monthly = run_query(
        conn,
        f"""
        WITH by_month AS (
            SELECT
                date_trunc('month', data_lancto) AS periodo,
                SUM(COALESCE(valor_ponderado_risco,0)) AS valor_risco,
                SUM(CASE WHEN {risk_expr} > 0 THEN 1 ELSE 0 END) AS total_atipicos
            FROM fact_ensemble
            WHERE data_lancto IS NOT NULL
            GROUP BY 1
            ORDER BY 1 DESC
            LIMIT 2
        )
        SELECT * FROM by_month ORDER BY periodo DESC
        """,
    )

    delta_risco = None
    delta_atipicos = None
    if len(monthly.index) >= 2:
        atual = monthly.iloc[0]
        anterior = monthly.iloc[1]
        delta_risco = float(atual.get("valor_risco", 0) or 0) - float(anterior.get("valor_risco", 0) or 0)
        delta_atipicos = int(float(atual.get("total_atipicos", 0) or 0) - float(anterior.get("total_atipicos", 0) or 0))

    row = df.iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    valor_total_mm = float(row["valor_total"] or 0.0) / 1_000_000.0
    valor_risco_mm = float(row["valor_risco"] or 0.0) / 1_000_000.0

    c1.metric(
        f"Quantidade de saídas entre {start_fmt} e {end_fmt}:",
        f"{int(row['total_pagamentos']):,}".replace(",", "."),
    )
    c2.metric(
        f"Total global de saídas entre {start_fmt} e {end_fmt} (R$MM):",
        f"R$ {format_brl(valor_total_mm)}",
    )
    c3.metric(
        "Quantidade de registros atípicos:",
        f"{int(row['total_atipicos']):,}".replace(",", "."),
        delta=(f"{delta_atipicos:+d}" if delta_atipicos is not None else None),
    )
    c4.metric(
        "Total global de saídas atípicas (R$MM):",
        f"R$ {format_brl(valor_risco_mm)}",
        delta=(f"R$ {format_brl(delta_risco)}" if delta_risco is not None else None),
    )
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
                    [data-testid='stMetricLabel'] { white-space: normal !important; overflow-wrap: anywhere; line-height: 1.2; }
                    [data-testid='stMetricLabel'] p { white-space: normal !important; overflow-wrap: anywhere; }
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
