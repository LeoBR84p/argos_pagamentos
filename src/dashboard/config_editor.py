"""Edicao auditavel de src/config.py via regex preservando estrutura do arquivo.

Aplica atribuicoes simples (KEY = literal) com backup em audit/ apenas quando ha
alteracao real no conteudo.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[1]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from helpers import get_general_logger, log_execution_event  # noqa: E402
from paths import AUDIT_DIR, CONFIG_PATH  # noqa: E402

from dashboard.state import update_stage_status  # noqa: E402


def python_literal(value: Any) -> str:
    """Converte valor Python para literal valido em arquivo de configuracao."""
    if isinstance(value, str):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(float(value))
    return json.dumps(value, ensure_ascii=True)


def apply_config_updates(config_text: str, updates: dict[str, Any]) -> str:
    """Atualiza atribuicoes simples no config.py preservando comentarios e estrutura geral."""
    out = config_text
    for key, value in updates.items():
        replacement = f"{key} = {python_literal(value)}"
        pattern = re.compile(rf"^{re.escape(key)}\s*=\s*.*$", flags=re.MULTILINE)
        if pattern.search(out):
            out = pattern.sub(replacement, out, count=1)
    return out


def save_config_updates(updates: dict[str, Any], executed_file: str) -> Path | None:
    """Aplica alteracoes no config.py; gera backup auditavel somente se houve mudanca real."""
    original_text = CONFIG_PATH.read_text(encoding="utf-8")
    updated_text = apply_config_updates(original_text, updates)

    logger = get_general_logger(executed_file)
    now = datetime.now()

    if updated_text == original_text:
        log_execution_event(
            logger,
            executed_file=executed_file,
            process_step="setup - salvar configuracao",
            start_time=now,
            end_time=now,
            result="nenhuma alteracao detectada",
        )
        return None

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    backup_path = AUDIT_DIR / f"config.py.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    shutil.copy2(CONFIG_PATH, backup_path)
    CONFIG_PATH.write_text(updated_text, encoding="utf-8")

    log_execution_event(
        logger,
        executed_file=executed_file,
        process_step="setup - salvar configuracao",
        start_time=now,
        end_time=now,
        result=f"backup={backup_path.name}",
    )
    update_stage_status("setup", "concluido")
    return backup_path
