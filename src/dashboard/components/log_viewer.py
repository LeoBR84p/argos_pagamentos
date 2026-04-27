"""Componente de exibicao de logs (validacao pos-ETL e leitura de tail)."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from paths import INPUT_DIR, OUTPUT_DIR, PANEL_TRAIN_PATH, PROJ_DIR  # noqa: E402


def read_tail_text(path: Path, lines: int = 20) -> str:
    """Le as ultimas linhas de arquivo texto com fallback para mensagem amigavel."""
    if not path.exists():
        return "Arquivo nao encontrado."
    text = path.read_text(encoding="utf-8", errors="replace")
    chunk = text.splitlines()[-max(lines, 1):]
    return "\n".join(chunk)


def latest_outputs() -> list[dict[str, str]]:
    """Lista arquivos recentes de output para rastreabilidade de pontuacao."""
    rows: list[dict[str, str]] = []
    dirs = [OUTPUT_DIR, OUTPUT_DIR / "analyze"]
    for base in dirs:
        if not base.exists():
            continue
        for path in sorted(base.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]:
            if not path.is_file():
                continue
            mtime = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
            rows.append(
                {
                    "arquivo": str(path.relative_to(PROJ_DIR)).replace("\\", "/"),
                    "modificado_em": mtime,
                    "tamanho_kb": f"{path.stat().st_size / 1024.0:.1f}",
                }
            )
    return rows


def render_etl_validation_card(st: Any, script_rel: str) -> None:
    """Renderiza card de validacao pos-ETL com tamanho, contagem, intervalo de datas e nulos."""
    artifact_map: dict[str, Path] = {
        "base_users.py": PROJ_DIR / "input" / "processed" / "base_users.parquet",
        "base_bp.py": PROJ_DIR / "input" / "processed" / "base_bp.parquet",
        "features.py": PANEL_TRAIN_PATH,
    }
    if script_rel == "ingestion.py":
        sap_files = sorted(INPUT_DIR.glob("sap_fbl1n_*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not sap_files:
            return
        target = sap_files[0]
    else:
        target = artifact_map.get(script_rel, Path())
        if not target.exists():
            return

    try:
        import pyarrow.parquet as pq  # noqa: PLC0415
        import pandas as pd  # noqa: PLC0415

        meta = pq.read_metadata(target)
        n_rows = meta.num_rows
        size_mb = target.stat().st_size / (1024 * 1024)
        st.markdown(f"**Validacao pos-execucao — {target.name}**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Registros", f"{n_rows:,}")
        c2.metric("Tamanho (MB)", f"{size_mb:,.2f}")

        schema_cols = set(meta.schema.names) if hasattr(meta.schema, "names") else set()
        date_col = next((c for c in ["data_lancto", "data", "data_doc"] if c in schema_cols), None)
        if date_col:
            df_dates = pd.read_parquet(target, columns=[date_col])
            if len(df_dates) > 0:
                dt_min = pd.to_datetime(df_dates[date_col], errors="coerce").min()
                dt_max = pd.to_datetime(df_dates[date_col], errors="coerce").max()
                c3.metric(
                    "Periodo",
                    f"{dt_min:%Y-%m-%d} a {dt_max:%Y-%m-%d}" if pd.notna(dt_min) else "—",
                )
                dts = pd.to_datetime(df_dates[date_col], errors="coerce").dropna()
                if len(dts) > 0:
                    months = dts.dt.to_period("M")
                    vol = months.value_counts().sort_index()
                    if len(vol) >= 2:
                        media_hist = vol.iloc[:-1].mean()
                        ultimo = vol.iloc[-1]
                        delta_pct = ((ultimo - media_hist) / media_hist * 100) if media_hist else 0.0
                        st.caption(
                            f"Volume ultimo mes ({vol.index[-1]}): {int(ultimo):,} | "
                            f"media meses anteriores: {media_hist:,.1f} | "
                            f"variacao: {delta_pct:+.1f}%"
                        )
                        df_vol = pd.DataFrame({"mes": vol.index.astype(str), "registros": vol.values})
                        st.bar_chart(df_vol.set_index("mes"))

        # Contagem de nulos via metadata do parquet (zero-cost: nao le dados),
        # somando null_count por column chunk em todos os row groups.
        try:
            schema_arrow = meta.schema.to_arrow_schema() if hasattr(meta.schema, "to_arrow_schema") else None
            col_names = list(schema_arrow.names) if schema_arrow is not None else list(meta.schema.names)
            nulls_by_col: dict[str, int] = {name: 0 for name in col_names}
            for rg in range(meta.num_row_groups):
                rg_meta = meta.row_group(rg)
                for ci in range(rg_meta.num_columns):
                    col_meta = rg_meta.column(ci)
                    name = col_names[ci] if ci < len(col_names) else col_meta.path_in_schema
                    nulls_by_col[name] = nulls_by_col.get(name, 0) + int(col_meta.statistics.null_count or 0) if col_meta.statistics is not None else nulls_by_col.get(name, 0)
            if n_rows > 0:
                items = [(c, v) for c, v in nulls_by_col.items() if v > 0]
                items.sort(key=lambda kv: kv[1], reverse=True)
                top = items[:10]
                if top:
                    df_nulls = pd.DataFrame(
                        {
                            "coluna": [c for c, _ in top],
                            "nulos": [v for _, v in top],
                            "% nulos": [round(v / n_rows * 100, 2) for _, v in top],
                        }
                    )
                    st.caption("Top 10 colunas com nulos:")
                    st.dataframe(df_nulls)
        except Exception as exc_meta:  # noqa: BLE001
            st.caption(f"Estatisticas de nulos indisponiveis: {exc_meta}")
    except Exception as exc:  # noqa: BLE001
        st.caption(f"Nao foi possivel ler metadados do arquivo gerado: {exc}")
