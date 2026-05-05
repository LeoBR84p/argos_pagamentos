"""Job registry — lê/escreve data/job_registry.json e envia SIGTERM para cancelar."""
from __future__ import annotations

import json
import os
import signal
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "data" / "job_registry.json"

JobStatus = Literal["running", "done", "error"]


@dataclass
class JobRecord:
    job_id: str
    pid: int
    name: str
    phase: str
    step: str
    status: JobStatus
    started_at: str
    finished_at: str = ""
    result: str = ""


def _load() -> list[dict]:
    if not _REGISTRY_PATH.exists():
        return []
    try:
        return json.loads(_REGISTRY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save(records: list[dict]) -> None:
    _REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    _REGISTRY_PATH.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


def list_jobs() -> list[JobRecord]:
    return [JobRecord(**r) for r in _load()]


def register_job(record: JobRecord) -> None:
    records = _load()
    records.append(asdict(record))
    _save(records)


def update_job(job_id: str, **kwargs) -> None:
    records = _load()
    for r in records:
        if r.get("job_id") == job_id:
            r.update(kwargs)
    _save(records)


def cancel_job(job_id: str) -> bool:
    """Envia SIGTERM ao processo do job. Retorna True se o sinal foi enviado."""
    records = _load()
    for r in records:
        if r.get("job_id") == job_id and r.get("status") == "running":
            pid = r.get("pid", 0)
            try:
                os.kill(pid, signal.SIGTERM)
                r["status"] = "error"
                r["result"] = "cancelado pelo usuário"
                r["finished_at"] = datetime.now().isoformat(timespec="seconds")
                _save(records)
                return True
            except (ProcessLookupError, PermissionError):
                return False
    return False


def clear_finished() -> None:
    records = [r for r in _load() if r.get("status") == "running"]
    _save(records)
