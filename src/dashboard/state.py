"""Gerencia estado operacional do dashboard em log/dashboard_state.json.

Funcoes utilitarias para ler, persistir e atualizar o status das macroetapas
(setup, etl, treinamento, drift, pontuacao) do pipeline Argos.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[1]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from paths import LOG_DIR  # noqa: E402

_DEFAULT_STATE: dict[str, dict[str, str]] = {
    "setup": {"status": "nao_executado", "ultima_execucao": ""},
    "etl": {"status": "nao_executado", "ultima_execucao": ""},
    "treinamento": {"status": "nao_executado", "ultima_execucao": ""},
    "drift": {"status": "nao_executado", "ultima_execucao": ""},
    "pontuacao": {"status": "nao_executado", "ultima_execucao": ""},
}


def dashboard_state_path() -> Path:
    """Retorna caminho padrao do arquivo de estado do dashboard."""
    return LOG_DIR / "dashboard_state.json"


def load_dashboard_state() -> dict[str, Any]:
    """Carrega estado operacional do dashboard a partir de log/dashboard_state.json.

    Em caso de arquivo ausente, JSON corrompido ou erro de IO, retorna o
    estado padrao (todas as macroetapas em ``nao_executado``) e registra a
    causa em log para evitar recuperacao silenciosa.
    """
    path = dashboard_state_path()
    base: dict[str, Any] = {k: dict(v) for k, v in _DEFAULT_STATE.items()}
    if not path.exists():
        return base
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        import logging
        logging.getLogger("dashboard.state").warning(
            "load_dashboard_state: %s ilegivel (%s); retornando estado padrao",
            path,
            exc,
        )
        return base
    for key in base:
        if key in loaded and isinstance(loaded[key], dict):
            base[key].update(loaded[key])
    return base


def update_stage_status(stage_key: str, status: str) -> None:
    """Atualiza status de uma macroetapa e persiste no arquivo de estado."""
    state = load_dashboard_state()
    if stage_key not in state:
        return
    state[stage_key]["status"] = status
    state[stage_key]["ultima_execucao"] = datetime.now().isoformat(timespec="seconds")
    path = dashboard_state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=True, indent=2), encoding="utf-8")
