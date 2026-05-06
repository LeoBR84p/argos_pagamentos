"""Job registry — lê/escreve data/job_registry.json e gerencia cancelamento de processos."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict, dataclass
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
    output: str = ""  # saída completa do terminal capturada durante a execução
    step_current: int = 0   # última etapa concluída (0 = ainda não iniciou)
    step_total: int = 0     # total de etapas do pipeline (0 = desconhecido)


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


def _pid_alive(pid: int) -> bool:
    """Verifica se um processo está ativo sem enviar sinal."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        result = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
        )
        return str(pid) in result.stdout
    # POSIX: tenta enviar sinal 0 (só verifica existência)
    import os
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # processo existe mas sem permissão


def _terminate_pid(pid: int) -> bool:
    """Termina forçosamente um processo pelo PID. Retorna True em caso de sucesso."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        result = subprocess.run(
            ["taskkill", "/F", "/PID", str(pid)],
            capture_output=True,
        )
        return result.returncode == 0
    import os, signal
    try:
        os.kill(pid, signal.SIGTERM)
        return True
    except (ProcessLookupError, PermissionError):
        return False




def list_jobs() -> list[JobRecord]:
    """Retorna todos os jobs; reconcilia jobs 'running' cujo processo já morreu."""
    records = _load()
    changed = False
    for r in records:
        if r.get("status") == "running" and not _pid_alive(r.get("pid", 0)):
            r["status"] = "error"
            r["result"] = "processo encerrado inesperadamente"
            r["finished_at"] = datetime.now().isoformat(timespec="seconds")
            changed = True
    if changed:
        _save(records)
    return [JobRecord(**r) for r in records]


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
    """Termina o processo do job e marca status como 'error'. Retorna True se conseguiu."""
    records = _load()
    for r in records:
        if r.get("job_id") == job_id and r.get("status") == "running":
            pid = r.get("pid", 0)
            _terminate_pid(pid)  # melhor esforço; ignora falhas de permissão
            r["status"] = "error"
            r["result"] = "cancelado pelo usuário"
            r["finished_at"] = datetime.now().isoformat(timespec="seconds")
            _save(records)
            return True
    return False


def clear_finished() -> None:
    records = [r for r in _load() if r.get("status") == "running"]
    _save(records)
