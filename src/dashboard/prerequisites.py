"""Verificacao de pre-requisitos por script do pipeline Argos.

Mapeia cada script (.py) para os artefatos exigidos antes da execucao. Retorna
(ok, lista_de_faltantes_relativos_ao_projeto).
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_LOCAL = Path(__file__).resolve().parents[1]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from paths import (  # noqa: E402
    AWS_KEY_PATH,
    DICT_DESTINO_IK_PATH,
    DICT_AREA_DEPTO_IK_PATH,
    INPUT_DIR,
    OUTPUT_DIR,
    PANEL_SCORE_PATH,
    PANEL_TRAIN_PATH,
    PROJ_DIR,
    SRC_DIR,
)


def check_prerequisites(script_rel: str) -> tuple[bool, list[str]]:
    """Verifica se artefatos exigidos por um script existem. Retorna (ok, lista de faltantes)."""
    rel = script_rel.replace("\\", "/")
    paths_required: list[Path] = []

    if rel in {"ingestion.py", "base_users.py", "base_bp.py"}:
        paths_required = []
    elif rel == "features.py":
        sap_files = list(INPUT_DIR.glob("sap_fbl1n_*.parquet"))
        if not sap_files:
            return False, ["input/sap_fbl1n_*.parquet"]
        return True, []
    elif rel in {"train_embedding_ik.py", "analyze_embedding.py"}:
        paths_required = [PANEL_TRAIN_PATH]
    elif rel == "set_embedding.py":
        decisions_dir = SRC_DIR / "analyze"
        decisions = list(decisions_dir.glob("embedding_decisions_*.json"))
        static_decision = decisions_dir / "embedding_decisions.json"
        if not decisions and not static_decision.exists():
            return False, ["src/analyze/embedding_decisions_*.json"]
        return True, []
    elif rel.startswith("models/"):
        paths_required = [PANEL_TRAIN_PATH, DICT_DESTINO_IK_PATH, DICT_AREA_DEPTO_IK_PATH]
    elif rel == "analyze_contamination.py":
        if not list(OUTPUT_DIR.glob("*.parquet")):
            return False, ["output/*.parquet (resultados de modelos)"]
        return True, []
    elif rel == "set_contamination.py":
        decisions = list((SRC_DIR / "analyze").glob("contamination_decisions_*.json"))
        if not decisions:
            return False, ["src/analyze/contamination_decisions_*.json"]
        return True, []
    elif rel == "dashboard/drift_monitor.py":
        paths_required = [PANEL_TRAIN_PATH, PANEL_SCORE_PATH]
    elif rel in {"probability.py", "outcome_reader.py"}:
        paths_required = [PANEL_SCORE_PATH]
    elif rel == "analyze_ia.py":
        paths_required = [AWS_KEY_PATH]
    elif rel == "build_db.py":
        if not list(OUTPUT_DIR.glob("*.parquet")):
            return False, ["output/*.parquet (resultados finais)"]
        return True, []

    missing = [str(p.relative_to(PROJ_DIR)).replace("\\", "/") for p in paths_required if not p.exists()]
    return (len(missing) == 0, missing)
