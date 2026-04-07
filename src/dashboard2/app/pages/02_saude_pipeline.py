from __future__ import annotations

import re
from typing import Any

import pandas as pd

from dashboard2.app.data_access import render_component_ia_panel, run_query


TAB_ID = "tab_saude_pipeline"
ETAPA_RE = re.compile(r"^\s*(\d+)\s*/\s*(\d+)")


SECTION_META: dict[str, dict[str, str]] = {
    "sp_matriz_status": {
        "title": "Matriz de status",
        "tooltip": (
            "Tabela com cada artefato-fonte e seu status (ok ou faltante). "
            "Qualquer artefato faltante indica que o dado correspondente não alimentou o dashboard."
        ),
    },
    "sp_gantt_execucao": {
        "title": "Gantt de execução",
        "tooltip": (
            "Diagrama de Gantt com janelas de execução (início/fim) por arquivo. "
            "A leitura prioriza cada execução individual para identificar gargalos e sobreposições."
        ),
    },
    "sp_metricas_resultado": {
        "title": "Métricas de resultado",
        "tooltip": (
            "Tabela com arquivo, etapa e resultado do log, descrevendo a ação realizada. "
            "Strings de erro ou contagens zeradas merecem investigação."
        ),
    },
    "sp_alerta_regressao": {
        "title": "Tempo médio de execução",
        "tooltip": (
            "Duração média de execução por arquivo calculada a partir dos logs históricos. "
            "Desvios relevantes contra o histórico sugerem regressão de performance."
        ),
    },
}


def render(st: Any, px: Any, conn: Any, manifest: dict[str, Any]) -> None:
    """Renderiza monitoramento de saúde do pipeline."""
    st.subheader("Aba Saúde do Pipeline")

    _render_section_title(st, "sp_matriz_status")
    status_rows = []
    for key in ["painel_score", "base_bp", "analise", "ia_report", "pipeline_log", "drift_log"]:
        digest = manifest.get("hashes", {}).get(key, "")
        status_rows.append({"artefato": key, "status": "ok" if digest else "faltante"})
    st.dataframe(status_rows, use_container_width=True)

    logs = run_query(conn, "SELECT arquivo, etapa, inicio, fim, resultado FROM fact_pipeline_log LIMIT 5000")
    gantt_exec = _build_execution_windows(logs)

    _render_section_title(st, "sp_metricas_resultado")
    metricas = run_query(conn, "SELECT arquivo, etapa, resultado FROM fact_pipeline_log LIMIT 3000")
    st.markdown("##### Tabela de métricas (com filtro por coluna)")
    _render_filterable_table(st, metricas, key_prefix="sp_metricas_table")

    _render_section_title(st, "sp_alerta_regressao")
    baseline = pd.DataFrame(columns=["arquivo", "duracao_media_seg", "duracao_media_mm"])
    if not gantt_exec.empty and {"arquivo", "duracao_seg"}.issubset(set(gantt_exec.columns)):
        baseline = (
            gantt_exec.groupby("arquivo", dropna=False)["duracao_seg"]
            .mean()
            .reset_index(name="duracao_media_seg")
            .sort_values("duracao_media_seg", ascending=False)
            .reset_index(drop=True)
        )
        baseline["duracao_media_mm"] = baseline["duracao_media_seg"].map(_seconds_to_minutes)
    st.dataframe(baseline, use_container_width=True)

    render_component_ia_panel(
        st=st,
        conn=conn,
        available_components={
            "sp_matriz_status": {"status_rows": status_rows},
            "sp_metricas_resultado": {"metricas": metricas.head(30).to_dict("records") if not metricas.empty else []},
            "sp_alerta_regressao": {"baseline": baseline.head(30).to_dict("records") if not baseline.empty else []},
        },
        tab_id=TAB_ID,
        key_suffix="pipeline",
    )


def _render_section_title(st: Any, section_id: str) -> None:
    """Renderiza título com tooltip e fallback para versões antigas do Streamlit."""
    meta = SECTION_META[section_id]
    try:
        st.subheader(meta["title"], help=meta["tooltip"])
    except TypeError:
        st.subheader(meta["title"])
        st.caption(meta["tooltip"])


def _build_execution_windows(logs: pd.DataFrame) -> pd.DataFrame:
    """Monta janelas por execução completa: do início 1/X ao fim X/X imediatamente anterior."""
    cols = ["arquivo", "etapa", "inicio", "fim", "inicio_exec", "fim_exec", "duracao_seg", "duracao_hhmm"]
    if logs.empty or not {"arquivo", "inicio", "fim"}.issubset(set(logs.columns)):
        return pd.DataFrame(columns=cols)

    df = logs.copy()
    df["inicio"] = pd.to_datetime(df["inicio"], errors="coerce")
    df["fim"] = pd.to_datetime(df["fim"], errors="coerce")
    df = df[df["arquivo"].notna()].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)

    etapa_ordem = df["etapa"].astype(str).map(_parse_etapa_ordem)
    df["etapa_idx"] = etapa_ordem.map(lambda x: x[0])
    df["etapa_total"] = etapa_ordem.map(lambda x: x[1])

    rows: list[dict[str, Any]] = []
    for arquivo, grp in df.groupby("arquivo", dropna=False):
        g = grp.copy()
        g = g[g["fim"].notna()].sort_values("fim").reset_index(drop=True)
        if g.empty:
            continue

        first_steps = g[(g["etapa_idx"] == 1) & g["inicio"].notna()].copy()
        if first_steps.empty:
            continue

        finals = g[(g["etapa_idx"].notna()) & (g["etapa_total"].notna()) & (g["etapa_idx"] == g["etapa_total"])].copy()
        if finals.empty:
            continue

        for _, end_row in finals.iterrows():
            fim = end_row["fim"]
            total = int(end_row["etapa_total"])

            starts_same_total = first_steps[
                (first_steps["inicio"] <= fim)
                & (first_steps["etapa_total"].notna())
                & (first_steps["etapa_total"].astype(int) == total)
            ]
            if starts_same_total.empty:
                starts_same_total = first_steps[first_steps["inicio"] <= fim]
            if starts_same_total.empty:
                continue

            start_row = starts_same_total.sort_values("inicio").tail(1).iloc[0]
            inicio_exec = start_row["inicio"]
            if pd.isna(inicio_exec) or inicio_exec > fim:
                continue

            duracao_seg = float((fim - inicio_exec).total_seconds())
            if duracao_seg < 0:
                continue

            rows.append(
                {
                    "arquivo": str(arquivo),
                    "etapa": str(end_row.get("etapa", "")),
                    "inicio": inicio_exec,
                    "fim": fim,
                    "inicio_exec": inicio_exec,
                    "fim_exec": fim,
                    "duracao_seg": duracao_seg,
                    "duracao_hhmm": _seconds_to_hhmm(duracao_seg),
                }
            )

    if not rows:
        return pd.DataFrame(columns=cols)

    out = pd.DataFrame(rows)
    out = out.sort_values(["fim_exec", "arquivo"], ascending=[False, True]).reset_index(drop=True)
    return out


def _render_filterable_table(st: Any, df: pd.DataFrame, *, key_prefix: str) -> None:
    """Renderiza dataframe com filtros simples por coluna (contains)."""
    if df.empty:
        st.info("Sem dados para exibir.")
        return

    filtered = df.copy()
    with st.expander("Filtros por coluna", expanded=False):
        for i, col in enumerate(filtered.columns):
            key = f"{key_prefix}_{i}_{col}"
            val = st.text_input(f"Filtro {col}", key=key)
            if str(val).strip():
                filtered = filtered[
                    filtered[col].astype(str).str.contains(str(val).strip(), case=False, na=False)
                ]

    st.dataframe(filtered, use_container_width=True)


def _seconds_to_hhmm(value: Any) -> str:
    """Converte segundos para formato hh:mm."""
    try:
        total_seconds = int(round(float(value)))
    except (TypeError, ValueError):
        return ""
    total_seconds = max(0, total_seconds)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    return f"{hours:02d}:{minutes:02d}"


def _seconds_to_minutes(value: Any) -> float:
    """Converte segundos para minutos (somente minutos, com 2 casas)."""
    try:
        total_seconds = float(value)
    except (TypeError, ValueError):
        return 0.0
    return round(max(0.0, total_seconds) / 60.0, 2)


def _parse_etapa_ordem(etapa: str) -> tuple[int | None, int | None]:
    """Extrai ordem da etapa no formato N/TOTAL a partir do texto da etapa."""
    text = str(etapa or "").strip()
    match = ETAPA_RE.match(text)
    if not match:
        return None, None
    try:
        return int(match.group(1)), int(match.group(2))
    except (TypeError, ValueError):
        return None, None
