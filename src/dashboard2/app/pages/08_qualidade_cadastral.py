from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from dashboard2.app.data_access import parse_embedding_distances, render_component_ia_panel, run_query


TAB_ID = "tab_qualidade_cadastral"


def render(st: Any, px: Any, conn: Any) -> None:
    """Renderiza completude cadastral e lacunas de relacionamento."""
    st.subheader("Aba Qualidade Cadastral e Relacionamentos")

    st.markdown("#### qc_completude_campos")
    comp = run_query(
        conn,
        """
        SELECT
          SUM(cpf_cnpj_preenchido) AS cpf_ok,
          SUM(termo_preenchido) AS termo_ok,
          SUM(nome_preenchido) AS nome_ok,
          COUNT(*) AS total
        FROM dim_destino_bp
        """,
    )
    if not comp.empty:
        row = comp.iloc[0]
        total = max(float(row["total"]), 1.0)
        data = {
            "campo": ["cpf_cnpj", "termo", "nome"],
            "percentual": [
                float(row["cpf_ok"]) * 100.0 / total,
                float(row["termo_ok"]) * 100.0 / total,
                float(row["nome_ok"]) * 100.0 / total,
            ],
        }
        fig = px.bar(data, x="campo", y="percentual")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### qc_sem_match")
    missing = run_query(conn, "SELECT destino, cpf_cnpj, termo, nome FROM dim_destino_bp WHERE completude_total < 3 LIMIT 300")
    st.dataframe(missing, use_container_width=True)

    st.markdown("#### qc_conflitos")
    conflicts = run_query(
        conn,
        """
        SELECT destino, COUNT(DISTINCT cpf_cnpj) AS cpf_distintos,
               COUNT(DISTINCT termo) AS termo_distintos,
               COUNT(DISTINCT nome) AS nome_distintos
        FROM dim_destino_bp
        GROUP BY destino
        HAVING cpf_distintos > 1 OR termo_distintos > 1 OR nome_distintos > 1
        LIMIT 300
        """,
    )
    st.dataframe(conflicts, use_container_width=True)

    st.markdown("#### qc_destinos_oov")
    ia_rows = run_query(conn, "SELECT no_doc, destino, embedding_context_json FROM fact_ia LIMIT 2000")
    _ = parse_embedding_distances(ia_rows)
    oov_df = _extract_oov_destinos(ia_rows)
    st.dataframe(oov_df, use_container_width=True)

    st.markdown("#### qc_grafo_rede")
    graph_df = run_query(
        conn,
        """
        SELECT no_doc, destino, score_r_pct, cpf_cnpj
        FROM fact_ensemble
        LEFT JOIN dim_destino_bp USING (destino)
        ORDER BY score_r_pct DESC NULLS LAST
        LIMIT 150
        """,
    )
    st.dataframe(graph_df, use_container_width=True)
    net, edges = _network_points(graph_df)
    if not net.empty:
        fig = go.Figure()
        for _, e in edges.iterrows():
            fig.add_trace(
                go.Scatter(
                    x=[e["x0"], e["x1"]],
                    y=[e["y0"], e["y1"]],
                    mode="lines",
                    line={"width": 1, "color": "rgba(120,120,120,0.35)"},
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        for tipo in ["no_doc", "destino", "cpf_cnpj"]:
            subset = net[net["tipo"] == tipo]
            if subset.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=subset["x"],
                    y=subset["y"],
                    mode="markers",
                    name=tipo,
                    marker={"size": 8},
                    text=subset["node_id"],
                    hovertemplate="%{text}<extra></extra>",
                )
            )
        fig.update_layout(xaxis_title="Camada", yaxis_title="Ordem", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    render_component_ia_panel(
        st=st,
        conn=conn,
        available_components={
            "qc_completude_campos": {},
            "qc_sem_match": {"missing_data": missing.head(30).to_dict("records") if not missing.empty else []},
            "qc_conflitos": {"conflicts_data": conflicts.head(30).to_dict("records") if not conflicts.empty else []},
            "qc_destinos_oov": {"oov_sample": oov_df.head(40).to_dict("records") if not oov_df.empty else []},
            "qc_grafo_rede": {"network_sample": graph_df.head(40).to_dict("records") if not graph_df.empty else []},
        },
        tab_id=TAB_ID,
        key_suffix="qualidade",
    )


def _extract_oov_destinos(df: pd.DataFrame) -> pd.DataFrame:
    """Extrai destinos OOV com base no embedding_context_json de fact_ia."""
    if df.empty:
        return pd.DataFrame(columns=["no_doc", "destino", "modelo", "is_oov"])

    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        raw = str(row.get("embedding_context_json", "") or "").strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except Exception:
            continue

        destino_ctx = payload.get("destino", {})
        if not isinstance(destino_ctx, dict):
            continue
        for model_name, details in destino_ctx.items():
            is_oov = bool(details.get("is_oov", False)) if isinstance(details, dict) else False
            if is_oov:
                rows.append(
                    {
                        "no_doc": row.get("no_doc", ""),
                        "destino": row.get("destino", ""),
                        "modelo": model_name,
                        "is_oov": 1,
                    }
                )

    return pd.DataFrame(rows)


def _network_points(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monta coordenadas simples para visual de rede no_doc-destino-entidade."""
    if df.empty:
        return (
            pd.DataFrame(columns=["node_id", "tipo", "x", "y"]),
            pd.DataFrame(columns=["x0", "y0", "x1", "y1"]),
        )

    rows: list[dict[str, Any]] = []
    used: set[str] = set()
    edges: list[dict[str, float]] = []
    coords: dict[str, tuple[float, float]] = {}
    for i, (_, row) in enumerate(df.reset_index(drop=True).iterrows()):
        nd = f"no_doc:{row.get('no_doc','')}"
        ds = f"destino:{row.get('destino','')}"
        cp = f"cpf_cnpj:{row.get('cpf_cnpj','')}"
        y = float(i)

        if nd not in used:
            rows.append({"node_id": nd, "tipo": "no_doc", "x": 0.0, "y": y})
            used.add(nd)
            coords[nd] = (0.0, y)
        if ds not in used:
            rows.append({"node_id": ds, "tipo": "destino", "x": 1.0, "y": y})
            used.add(ds)
            coords[ds] = (1.0, y)
        if cp not in used and str(row.get("cpf_cnpj", "")).strip():
            rows.append({"node_id": cp, "tipo": "cpf_cnpj", "x": 2.0, "y": y})
            used.add(cp)
            coords[cp] = (2.0, y)

        x0, y0 = coords.get(nd, (0.0, y))
        x1, y1 = coords.get(ds, (1.0, y))
        edges.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1})
        if str(row.get("cpf_cnpj", "")).strip():
            x2, y2 = coords.get(cp, (2.0, y))
            edges.append({"x0": x1, "y0": y1, "x1": x2, "y1": y2})

    return pd.DataFrame(rows), pd.DataFrame(edges)
