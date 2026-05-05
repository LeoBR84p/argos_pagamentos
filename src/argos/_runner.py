"""Lançador de jobs em background — captura stdout/stderr e atualiza o registry ao finalizar."""
from __future__ import annotations

import subprocess
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

from nicegui import ui

from argos import jobs as job_registry
from argos.jobs import JobRecord

_SRC = Path(__file__).resolve().parents[1]

# Número máximo de linhas de saída preservadas no resultado do job.
_MAX_OUTPUT_LINES: int = 60


def _monitor(proc: subprocess.Popen[str], job_id: str) -> None:
    """Lê stdout+stderr do subprocesso e grava resultado no registry ao encerrar.

    Executa em thread separada (daemon). Captura as últimas `_MAX_OUTPUT_LINES`
    linhas não-vazias. Ao encerrar:
    - returncode 0  → status="done", result="concluído com sucesso"
    - returncode !=0 → status="error", result=últimas linhas de saída

    Args:
        proc: Processo filho com stdout capturado via PIPE (stderr redirecionado).
        job_id: ID do job no registry a ser atualizado.
    """
    lines: list[str] = []
    if proc.stdout is not None:
        for raw in iter(proc.stdout.readline, ""):
            line = raw.rstrip("\n")
            lines.append(line)
            if len(lines) > _MAX_OUTPUT_LINES:
                lines.pop(0)
        try:
            proc.stdout.close()
        except Exception:
            pass

    proc.wait()
    finished_at = datetime.now().isoformat(timespec="seconds")

    # Verifica se o job foi manualmente cancelado enquanto o processo ainda rodava.
    # Nesse caso, cancel_job() já gravou o resultado — não deve ser sobrescrito.
    current = next((j for j in job_registry.list_jobs() if j.job_id == job_id), None)
    if current is not None and current.status != "running":
        return

    output_text = "\n".join(lines)

    if proc.returncode == 0:
        job_registry.update_job(
            job_id,
            status="done",
            finished_at=finished_at,
            result="concluído com sucesso",
            output=output_text,
        )
    else:
        # Filtra linhas em branco; mantém as mais recentes
        relevant = [ln for ln in lines if ln.strip()]
        error_text = "\n".join(relevant) if relevant else f"returncode={proc.returncode}"
        job_registry.update_job(
            job_id,
            status="error",
            finished_at=finished_at,
            result=error_text,
            output=output_text,
        )


def launch_job(script: str, phase: str, step: str, name: str) -> None:
    """Lança script Python em subprocesso, registra job e inicia monitoramento de saída.

    Captura stdout e stderr juntos via PIPE. Em caso de erro (returncode != 0),
    as últimas linhas da saída são gravadas no campo `result` do job e exibidas
    na página /jobs como log de terminal.

    Args:
        script: Caminho relativo ao diretório src/ do script a executar.
        phase: Fase do pipeline (ex: "ETL").
        step: Etapa dentro da fase (ex: "extrair").
        name: Nome legível do job para exibição na UI.
    """
    job_id = str(uuid.uuid4())
    rec = JobRecord(
        job_id=job_id,
        pid=0,
        name=name,
        phase=phase,
        step=step,
        status="running",
        started_at=datetime.now().isoformat(timespec="seconds"),
    )
    proc = subprocess.Popen(
        [sys.executable, str(_SRC / script)],
        cwd=str(_SRC.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    rec.pid = proc.pid
    job_registry.register_job(rec)

    t = threading.Thread(target=_monitor, args=(proc, job_id), daemon=True)
    t.start()

    ui.notify(f"Job iniciado: {name} (pid={proc.pid})", type="positive")
