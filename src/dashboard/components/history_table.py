"""Tabela de historico de execucoes a partir de log/pipeline_log.jsonl."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[2]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from paths import GENERAL_LOG_PATH  # noqa: E402


def read_pipeline_log(scripts: list[str], limit: int = 10, log_path: Path | None = None) -> list[dict[str, Any]]:
    """Le pipeline_log.jsonl filtrando por arquivos relevantes da etapa, retornando os mais recentes."""
    target = log_path if log_path is not None else GENERAL_LOG_PATH
    if not target.exists():
        return []
    keep: list[dict[str, Any]] = []
    files_norm = {s.replace("\\", "/").split("/")[-1] for s in scripts}
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        arq = str(rec.get("arquivo", "")).replace("\\", "/").split("/")[-1]
        etapa = str(rec.get("etapa", ""))
        if arq in files_norm or any(
            s.replace("\\", "/").split("/")[-1].replace(".py", "") in etapa for s in scripts
        ):
            res = str(rec.get("resultado", ""))
            if len(res) > 120:
                res = res[:117] + "..."
            keep.append(
                {
                    "timestamp": rec.get("timestamp", ""),
                    "arquivo": arq,
                    "etapa": etapa,
                    "inicio": rec.get("inicio", ""),
                    "fim": rec.get("fim", ""),
                    "resultado": res,
                }
            )
    return keep[-limit:][::-1]


def render_history_expander(st: Any, stage_key: str, scripts: list[str]) -> None:
    """Renderiza expander com as 10 execucoes mais recentes filtradas por scripts."""
    with st.expander(f"Historico de execucoes — {stage_key}", expanded=False):
        rows = read_pipeline_log(scripts=scripts, limit=10)
        if not rows:
            st.caption("Nenhuma execucao registrada para esta etapa.")
            return
        import pandas as pd  # noqa: PLC0415
        df = pd.DataFrame(rows)
        cols = [c for c in ["timestamp", "arquivo", "etapa", "inicio", "fim", "resultado"] if c in df.columns]
        st.dataframe(df[cols] if cols else df)
