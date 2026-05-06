"""Página Jobs — monitoramento de processos em execução e histórico com logs."""
from __future__ import annotations

import html as _html
import json
from datetime import datetime
from pathlib import Path

from nicegui import ui

from argos import jobs as job_registry
from argos.jobs import JobRecord
from argos.layout import build_layout

_LOG_PATH = Path(__file__).resolve().parents[3] / "log" / "pipeline_log.jsonl"

_STATUS_COLOR: dict[str, str] = {
    "running": "#0095ff",
    "done": "#00d4aa",
    "error": "#ff4466",
    "cancelled": "#ffaa00",
}

_STATUS_LABEL: dict[str, str] = {
    "running": "EM EXECUÇÃO",
    "done": "CONCLUÍDO",
    "error": "ERRO",
    "cancelled": "CANCELADO",
}

def _job_color(job) -> str:
    """Retorna cor de acento baseada no status e, para erro, distingue cancelamento por usuário."""
    if job.status == "error" and "cancelado pelo usuário" in (job.result or ""):
        return _STATUS_COLOR["cancelled"]
    return _STATUS_COLOR.get(job.status, "#8899aa")


def _job_label(job) -> str:
    """Retorna rótulo de status legível para o job."""
    if job.status == "error" and "cancelado pelo usuário" in (job.result or ""):
        return _STATUS_LABEL["cancelled"]
    return _STATUS_LABEL.get(job.status, job.status.upper())


def _parse_ts(ts: str) -> datetime | None:
    """Converte string ISO para datetime; retorna None se vazia ou inválida."""
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return None


def _load_job_logs(job: JobRecord) -> list[dict]:
    """Lê pipeline_log.jsonl e retorna entradas dentro do intervalo de tempo do job.

    Filtra por timestamp >= started_at e, se finalizado, timestamp <= finished_at.
    Retorna lista vazia se o arquivo de log não existir ou o job não tiver timestamps.

    Args:
        job: Registro do job com started_at e finished_at.

    Returns:
        Lista de dicionários de log ordenados cronologicamente.
    """
    if not _LOG_PATH.exists():
        return []
    ts_start = _parse_ts(job.started_at)
    if ts_start is None:
        return []
    ts_end = _parse_ts(job.finished_at)

    entries: list[dict] = []
    for raw in _LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        ts_rec = _parse_ts(str(rec.get("timestamp", "")))
        if ts_rec is None:
            continue
        if ts_rec < ts_start:
            continue
        if ts_end is not None and ts_rec > ts_end:
            continue
        entries.append(rec)

    return entries


def _render_log_entries(container, job: JobRecord) -> None:
    """Renderiza tabela de eventos de log para o job fornecido."""
    container.clear()
    entries = _load_job_logs(job)
    with container:
        if not entries:
            ui.label("Nenhum evento de log encontrado para este intervalo.").style(
                "color: var(--argos-text-secondary); font-style: italic; font-size: 0.8rem;"
            )
            return
        with ui.element("table").style("width:100%; border-collapse:collapse; font-size:0.78rem;"):
            with ui.element("thead"):
                with ui.element("tr"):
                    for col in ("Timestamp", "Arquivo", "Etapa", "Início", "Fim", "Resultado"):
                        ui.element("th").style(
                            "text-align:left; padding:6px 10px; "
                            "background:var(--argos-table-th-bg); "
                            "color:var(--argos-accent-teal); "
                            "font-family:'Rajdhani',sans-serif; "
                            "letter-spacing:0.08em; border-bottom:1px solid var(--argos-border);"
                        ).text = col
            with ui.element("tbody"):
                for e in entries:
                    resultado = str(e.get("resultado", ""))
                    if len(resultado) > 80:
                        resultado = resultado[:77] + "…"
                    with ui.element("tr").style(
                        "border-bottom:1px solid var(--argos-border);"
                    ):
                        for val in (
                            e.get("timestamp", ""),
                            e.get("arquivo", ""),
                            e.get("etapa", ""),
                            e.get("inicio", ""),
                            e.get("fim", ""),
                            resultado,
                        ):
                            ui.element("td").style(
                                "padding:5px 10px; color:var(--argos-text-secondary);"
                            ).text = str(val)


def _render_running_section(container) -> None:
    """Atualiza a seção de jobs em execução (chamada pelo timer)."""
    container.clear()
    running = [j for j in job_registry.list_jobs() if j.status == "running"]
    with container:
        if not running:
            ui.label("Nenhum job em execução.").style(
                "color: var(--argos-text-secondary); font-style: italic; font-size: 0.9rem;"
            )
            return
        for job in running:
            color = _job_color(job)
            with ui.card().classes("w-full argos-job-card"):
                with ui.row().classes("items-center q-pa-sm"):
                    ui.icon("circle").style(f"color: {color}; font-size: 0.75rem;")
                    ui.label(job.name).style(
                        "color: var(--argos-text-primary); font-family: 'Rajdhani', sans-serif; "
                        "font-size: 1rem; font-weight: 600; flex: 1; padding-left: 8px;"
                    )
                    ui.label("EM EXECUÇÃO").style(f"color: {color}; font-size: 0.7rem; letter-spacing: 0.1em;")
                with ui.row().classes("q-px-sm q-pb-xs items-end"):
                    with ui.column().classes("col"):
                        ui.label(f"FASE: {job.phase}  ›  {job.step}").style(
                            "color: var(--argos-text-secondary); font-size: 0.8rem;"
                        )
                        ui.label(f"INÍCIO: {job.started_at}").style(
                            "color: var(--argos-text-secondary); font-size: 0.75rem;"
                        )
                        if job.step_total > 0:
                            progress_val = job.step_current / job.step_total
                            ui.linear_progress(value=progress_val, color=color).style(
                                "margin: 6px 0 2px 0;"
                            )
                            ui.label(f"Etapa {job.step_current}/{job.step_total}").style(
                                f"color: {color}; font-size: 0.72rem; letter-spacing: 0.05em;"
                            )
                    ui.button(
                        "Cancelar",
                        on_click=lambda j=job: job_registry.cancel_job(j.job_id),
                    ).props("flat dense").style("color: #ff4466;")


def _render_history_section(container) -> None:
    """Renderiza seção de histórico: jobs finalizados com expansão de logs."""
    container.clear()
    finished = [j for j in job_registry.list_jobs() if j.status != "running"]
    with container:
        if not finished:
            ui.label("Nenhum job finalizado no histórico.").style(
                "color: var(--argos-text-secondary); font-style: italic; font-size: 0.9rem;"
            )
            return
        for job in reversed(finished):
            color = _job_color(job)
            status_label = _job_label(job)
            # Saída do terminal: preferência por job.output; fallback para job.result multiline
            terminal_output = job.output if job.output else (
                job.result if "\n" in job.result else ""
            )
            exp = ui.expansion().classes("w-full").style(
                "background: var(--argos-bg-card); border: 1px solid var(--argos-border); "
                "border-radius: 8px; margin-bottom: 8px;"
            )
            with exp.add_slot("header"):
                with ui.row().classes("items-center full-width no-wrap q-py-xs"):
                    ui.icon("circle").style(
                        f"color: {color}; font-size: 0.75rem; flex-shrink: 0;"
                    )
                    ui.label(job.name).style(
                        "color: var(--argos-text-primary); font-family: 'Rajdhani', sans-serif; "
                        "font-size: 0.95rem; font-weight: 600; margin-left: 8px;"
                    )
            with exp:
                # Metadados do job
                with ui.row().classes("items-center q-mb-sm"):
                    ui.label(status_label).style(
                        f"color: {color}; font-size: 0.7rem; letter-spacing: 0.12em; "
                        "font-family: 'Rajdhani', sans-serif; font-weight: 700;"
                    )
                    ui.label(f"  |  FASE: {job.phase}  ›  {job.step}").style(
                        "color: var(--argos-text-secondary); font-size: 0.78rem;"
                    )
                with ui.row().classes("q-mb-sm"):
                    ui.label(f"INÍCIO: {job.started_at}").style(
                        "color: var(--argos-text-secondary); font-size: 0.75rem; margin-right: 16px;"
                    )
                    if job.finished_at:
                        ui.label(f"FIM: {job.finished_at}").style(
                            "color: var(--argos-text-secondary); font-size: 0.75rem;"
                        )
                if job.step_total > 0:
                    progress_val = job.step_current / job.step_total
                    step_label = (
                        f"Concluído em {job.step_current}/{job.step_total} etapas"
                        if job.status == "done"
                        else f"Interrompido na etapa {job.step_current}/{job.step_total}"
                    )
                    ui.linear_progress(value=progress_val, color=color).style(
                        "margin: 2px 0 2px 0;"
                    )
                    ui.label(step_label).style(
                        f"color: {color}; font-size: 0.72rem; letter-spacing: 0.05em; margin-bottom: 4px;"
                    )
                if terminal_output:
                    ui.label("SAÍDA DO TERMINAL").style(
                        "color: var(--argos-accent-teal); font-family: 'Rajdhani', sans-serif; "
                        "font-size: 0.7rem; letter-spacing: 0.15em; font-weight: 600; "
                        "margin-top: 4px; margin-bottom: 4px;"
                    )
                    ui.html(
                        '<pre style="'
                        "background:var(--argos-bg-deep);"
                        "border:1px solid var(--argos-border);"
                        "border-radius:4px;"
                        "padding:10px 14px;"
                        "font-family:'JetBrains Mono',monospace;"
                        "font-size:0.72rem;"
                        "color:#ff4466;"
                        "white-space:pre-wrap;"
                        "word-break:break-all;"
                        "max-height:300px;"
                        "overflow-y:auto;"
                        "margin-bottom:8px;"
                        'width:100%;">'
                        + _html.escape(terminal_output)
                        + "</pre>"
                    )
                elif job.result:
                    ui.label(f"RESULTADO: {job.result}").style(
                        "color: var(--argos-text-secondary); font-size: 0.75rem; "
                        "font-style: italic; margin-bottom: 8px;"
                    )
                # Tabela de logs
                ui.label("EVENTOS DO PIPELINE").style(
                    "color: var(--argos-accent-teal); font-family: 'Rajdhani', sans-serif; "
                    "font-size: 0.7rem; letter-spacing: 0.15em; font-weight: 600; margin-bottom: 4px;"
                )
                log_container = ui.column().classes("w-full")
                _render_log_entries(log_container, job)


@ui.page("/jobs")
def jobs_page() -> None:
    """Página de monitoramento de jobs em execução e histórico com logs do pipeline."""
    build_layout(page_title="Jobs")
    with ui.column().classes("w-full q-pa-lg gap-md"):

        # ── Cabeçalho ────────────────────────────────────────────────────────
        with ui.row().classes("items-center q-mb-xs"):
            ui.label("Jobs").classes("text-h5 text-weight-bold col-grow")
            ui.button(
                "Limpar finalizados",
                icon="delete_sweep",
                on_click=lambda: (job_registry.clear_finished(), history_container.clear(),
                                  _render_history_section(history_container)),
            ).props("flat").style(
                "color: var(--argos-text-secondary); border: 1px solid var(--argos-border); "
                "border-radius: 4px; font-size: 0.75rem; letter-spacing: 0.1em;"
            )
        ui.separator()

        # ── Em execução (auto-refresh) ────────────────────────────────────────
        ui.label("EM EXECUÇÃO").style(
            "color: var(--argos-accent-teal); font-family: 'Rajdhani', sans-serif; "
            "font-size: 0.7rem; letter-spacing: 0.2em; font-weight: 600;"
        )
        running_container = ui.column().classes("w-full gap-sm q-mb-md")
        _render_running_section(running_container)

        ui.separator()

        # ── Histórico (auto-refresh quando jobs finalizam) ────────────────────
        with ui.row().classes("items-center q-mt-xs q-mb-xs"):
            ui.label("HISTÓRICO").style(
                "color: var(--argos-accent-teal); font-family: 'Rajdhani', sans-serif; "
                "font-size: 0.7rem; letter-spacing: 0.2em; font-weight: 600; flex: 1;"
            )
            history_container: ui.column = ui.column()  # forward ref para closure

            ui.button(
                icon="refresh",
                on_click=lambda: _render_history_section(history_container),
            ).props("flat round dense").style("color: var(--argos-text-secondary);")

        history_container = ui.column().classes("w-full gap-sm")
        _render_history_section(history_container)

        # Timer unificado: atualiza running E detecta transições para histórico
        _prev_finished: list[int] = [0]

        def _tick() -> None:
            _render_running_section(running_container)
            all_jobs = job_registry.list_jobs()
            finished_count = sum(1 for j in all_jobs if j.status != "running")
            if finished_count != _prev_finished[0]:
                _prev_finished[0] = finished_count
                _render_history_section(history_container)

        ui.timer(2.0, _tick)
