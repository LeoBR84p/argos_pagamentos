from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime
from typing import Any

import pandas as pd

from dashboard2.app.data_access import ensemble_risk_expr, run_query


TAB_ID = "tab_exportacao"


def render(st: Any, conn: Any) -> None:
    """Renderiza exportação de evidências e registro de sessão."""
    st.subheader("Aba Exportação e Evidências")
    risk_expr = ensemble_risk_expr(conn)

    base = run_query(conn, f"SELECT * FROM fact_ensemble ORDER BY {risk_expr} DESC NULLS LAST LIMIT 5000")
    st.markdown("#### exp_gerador_relatorio")
    st.dataframe(base.head(100), use_container_width=True)

    selected_docs = []
    if not base.empty and "no_doc" in base.columns:
        opts = base["no_doc"].astype(str).dropna().unique().tolist()
        selected_docs = st.multiselect("Selecionar no_doc para exportar", options=opts, default=opts[:10])

    export_df = base.copy()
    if selected_docs and "no_doc" in export_df.columns:
        export_df = export_df[export_df["no_doc"].astype(str).isin([str(v) for v in selected_docs])].copy()

    st.markdown("#### exp_formatos")
    csv_bytes = export_df.to_csv(sep=";", index=False).encode("utf-8")
    st.download_button(
        label="exp_formatos - baixar CSV",
        data=csv_bytes,
        file_name=f"dashboard2_evidencias_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )

    xlsx_buffer = io.BytesIO()
    with pd.ExcelWriter(xlsx_buffer, engine="openpyxl") as writer:
        export_df.to_excel(writer, index=False, sheet_name="evidencias")
    st.download_button(
        label="exp_formatos - baixar XLSX",
        data=xlsx_buffer.getvalue(),
        file_name=f"dashboard2_evidencias_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    st.info("Exportação PDF será implementada em versão futura. Nesta versão: CSV e XLSX.")

    st.markdown("#### exp_pacote_caso")
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("evidencias.csv", csv_bytes)
        zf.writestr(
            "metadata.json",
            json.dumps(
                {
                    "generated_at": datetime.now().isoformat(timespec="seconds"),
                    "total_rows": int(len(export_df)),
                    "selected_docs": [str(v) for v in selected_docs],
                },
                ensure_ascii=False,
                indent=2,
            ),
        )
    st.download_button(
        label="exp_pacote_caso - baixar ZIP",
        data=zip_buffer.getvalue(),
        file_name=f"dashboard2_pacote_caso_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
        mime="application/zip",
    )

    st.markdown("#### exp_log_sessao")
    if "exp_session_log" not in st.session_state:
        st.session_state["exp_session_log"] = []
    if st.button("Registrar exportação na sessão"):
        st.session_state["exp_session_log"].append(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "rows_exportadas": int(len(export_df)),
                "qtd_docs": int(len(selected_docs)),
            }
        )
    st.dataframe(st.session_state["exp_session_log"], use_container_width=True)
