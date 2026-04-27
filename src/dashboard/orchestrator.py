"""Orquestracao de subprocess.Popen com streaming, paralelismo e cancelamento.

Concentra a execucao auditada de scripts python via Popen, leitura assincrona de
stdout em thread + queue, atualizacao de placeholders Streamlit e logging em
pipeline_log.jsonl. Inclui terminacao com periodo de gracia (terminate -> wait
-> kill) e execucao paralela com pool de workers.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

SRC_LOCAL = Path(__file__).resolve().parents[1]
if str(SRC_LOCAL) not in sys.path:
    sys.path.insert(0, str(SRC_LOCAL))

from helpers import get_general_logger, log_execution_event  # noqa: E402
from paths import PROJ_DIR, SRC_DIR  # noqa: E402

from dashboard.state import update_stage_status  # noqa: E402

CANCEL_GRACE_SECONDS = 10


def drain_stream_to_queue(proc: subprocess.Popen[str], out_queue: queue.Queue[str]) -> None:
    """Le linhas do stdout do subprocess e enfileira para consumo pelo render thread."""
    try:
        if proc.stdout is None:
            return
        for line in iter(proc.stdout.readline, ""):
            out_queue.put(line)
    finally:
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass


def terminate_pid(pid: int, grace_seconds: int = CANCEL_GRACE_SECONDS) -> tuple[bool, str]:
    """Tenta encerrar processo no Windows com periodo de gracia: taskkill suave + escalada para /F.

    1) Envia taskkill /T (sem /F) e aguarda ate ``grace_seconds``.
    2) Se ainda vivo, envia taskkill /T /F.
    """
    soft = subprocess.run(
        ["taskkill", "/PID", str(pid), "/T"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    deadline = time.monotonic() + max(1, grace_seconds)
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True, f"PID {pid} encerrado (suave)."
        time.sleep(0.5)
    if not _pid_alive(pid):
        return True, f"PID {pid} encerrado (suave)."
    hard = subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if hard.returncode == 0 or not _pid_alive(pid):
        return True, f"PID {pid} encerrado (forcado apos {grace_seconds}s)."
    stderr = hard.stderr.strip() or hard.stdout.strip() or soft.stderr.strip() or "Falha ao encerrar processo."
    return False, stderr


def _pid_alive(pid: int) -> bool:
    """Retorna True se o PID continua ativo (consulta tasklist no Windows)."""
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        return str(pid) in proc.stdout
    except Exception:
        return False


def run_pipeline_step(
    stage_key: str,
    script_rel: str,
    etapa: str,
    executed_file: str,
    st: Any | None = None,
) -> tuple[bool, str]:
    """Executa script Python via Popen com streaming linha a linha e logs auditaveis."""
    script_path = (SRC_DIR / script_rel).resolve()
    if not script_path.exists():
        update_stage_status(stage_key, "erro")
        return False, f"Script nao encontrado: {script_path}"

    update_stage_status(stage_key, "em_execucao")
    logger = get_general_logger(executed_file)
    start_time = datetime.now()

    placeholder = st.empty() if st is not None else None
    if placeholder is not None:
        placeholder.info(f"Executando {script_rel}...")

    proc = subprocess.Popen(
        [sys.executable, "-u", str(script_path)],
        cwd=str(PROJ_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    if st is not None:
        try:
            st.session_state["running_pid"] = proc.pid
            st.session_state["running_script"] = script_rel
        except Exception:
            pass

    out_queue: queue.Queue[str] = queue.Queue()
    reader = threading.Thread(target=drain_stream_to_queue, args=(proc, out_queue), daemon=True)
    reader.start()

    collected: list[str] = []
    last_render = time.monotonic()
    while True:
        try:
            line = out_queue.get(timeout=0.2)
        except queue.Empty:
            line = None

        if line is not None:
            collected.append(line)
            now = time.monotonic()
            if placeholder is not None and (now - last_render) > 0.25:
                placeholder.code("".join(collected[-200:]), language="text")
                last_render = now

        if proc.poll() is not None and out_queue.empty():
            break

    reader.join(timeout=1.0)
    end_time = datetime.now()
    ok = proc.returncode == 0
    output = "".join(collected)

    if placeholder is not None:
        placeholder.code(output[-8000:] if output else "(sem saida)", language="text")

    if st is not None:
        try:
            st.session_state.pop("running_pid", None)
            st.session_state.pop("running_script", None)
        except Exception:
            pass

    result_text = (
        f"returncode={proc.returncode}; "
        f"linhas_saida={len(collected)}; "
        f"duracao_s={(end_time - start_time).total_seconds():.1f}"
    )
    log_execution_event(
        logger,
        executed_file=executed_file,
        process_step=etapa,
        start_time=start_time,
        end_time=end_time,
        result=result_text,
    )
    update_stage_status(stage_key, "concluido" if ok else "erro")
    return ok, output


def run_step_sequence(
    stage_key: str,
    steps: list[tuple[str, str]],
    executed_file: str,
    st: Any,
) -> None:
    """Executa uma sequencia de scripts e interrompe no primeiro erro."""
    for script_rel, etapa in steps:
        ok, output = run_pipeline_step(
            stage_key=stage_key,
            script_rel=script_rel,
            etapa=etapa,
            executed_file=executed_file,
            st=st,
        )
        if ok:
            st.success(f"Concluido: {script_rel}")
        else:
            st.error(f"Falha em: {script_rel}")
            with st.expander("Saida completa"):
                st.code(output, language="text")
            return
    st.success("Sequencia concluida com sucesso.")


def run_steps_parallel(
    stage_key: str,
    scripts: list[str],
    etapa_prefix: str,
    executed_file: str,
    st: Any,
    max_workers: int | None = None,
) -> None:
    """Executa varios scripts em paralelo via subprocess.Popen com limite de workers."""
    if not scripts:
        return
    if max_workers is None or max_workers <= 0:
        max_workers = min(8, max(1, (os.cpu_count() or 4)))

    logger = get_general_logger(executed_file)
    update_stage_status(stage_key, "em_execucao")

    pending = list(scripts)
    placeholders: dict[str, Any] = {}
    procs: dict[str, subprocess.Popen[str]] = {}
    starts: dict[str, datetime] = {}
    queues: dict[str, queue.Queue[str]] = {}
    collected: dict[str, list[str]] = {}
    results: dict[str, tuple[bool, float]] = {}

    st.markdown(f"**Execucao paralela:** {etapa_prefix} | workers={max_workers} | scripts={len(scripts)}")

    def _start_one(script_rel: str) -> None:
        """Inicia um Popen e thread reader para um script."""
        script_path = (SRC_DIR / script_rel).resolve()
        starts[script_rel] = datetime.now()
        placeholders[script_rel] = st.empty()
        placeholders[script_rel].info(f"Executando {script_rel}...")
        proc = subprocess.Popen(
            [sys.executable, "-u", str(script_path)],
            cwd=str(PROJ_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        procs[script_rel] = proc
        queues[script_rel] = queue.Queue()
        collected[script_rel] = []
        threading.Thread(
            target=drain_stream_to_queue, args=(proc, queues[script_rel]), daemon=True
        ).start()

    while pending and len(procs) < max_workers:
        _start_one(pending.pop(0))

    last_render = time.monotonic()
    while procs or pending:
        finished_now: list[str] = []
        for script_rel, proc in procs.items():
            try:
                while True:
                    line = queues[script_rel].get_nowait()
                    collected[script_rel].append(line)
            except queue.Empty:
                pass
            if proc.poll() is not None and queues[script_rel].empty():
                finished_now.append(script_rel)

        now = time.monotonic()
        if (now - last_render) > 0.4:
            for script_rel in list(procs.keys()):
                tail = "".join(collected[script_rel][-40:]) or "(sem saida)"
                placeholders[script_rel].code(f"[{script_rel}]\n{tail}", language="text")
            last_render = now

        for script_rel in finished_now:
            proc = procs.pop(script_rel)
            end_t = datetime.now()
            ok = proc.returncode == 0
            duration = (end_t - starts[script_rel]).total_seconds()
            results[script_rel] = (ok, duration)
            log_execution_event(
                logger,
                executed_file=executed_file,
                process_step=f"{etapa_prefix}: {Path(script_rel).stem}",
                start_time=starts[script_rel],
                end_time=end_t,
                result=(
                    f"returncode={proc.returncode}; "
                    f"linhas_saida={len(collected[script_rel])}; "
                    f"duracao_s={duration:.1f}"
                ),
            )
            output_tail = "".join(collected[script_rel])[-4000:] or "(sem saida)"
            status_label = "OK" if ok else "ERRO"
            placeholders[script_rel].code(
                f"[{script_rel}] -> {status_label} ({duration:.1f}s)\n{output_tail}",
                language="text",
            )
            while pending and len(procs) < max_workers:
                _start_one(pending.pop(0))

        if not procs and not pending:
            break
        time.sleep(0.1)

    n_ok = sum(1 for ok, _ in results.values() if ok)
    n_fail = len(results) - n_ok
    total_dur = sum(d for _, d in results.values())
    if n_fail == 0:
        st.success(f"Concluido: {n_ok}/{len(results)} scripts OK em {total_dur:.1f}s totais.")
        update_stage_status(stage_key, "concluido")
    else:
        falhos = [s for s, (ok, _) in results.items() if not ok]
        st.error(f"Falhas: {n_fail}/{len(results)} | scripts: {', '.join(falhos)}")
        update_stage_status(stage_key, "erro")
