"""Layout base — header, gaveta esquerda (nav) e gaveta direita (jobs)."""
from __future__ import annotations

from nicegui import ui

from argos import jobs as job_registry

_NAV_ITEMS = [
    ("🏠", "Home", "/"),
    ("🗄️", "ETL", "/etl"),
    ("🧠", "Treino", "/treino"),
    ("🎯", "Score", "/score"),
    ("🔍", "Análise", "/analise"),
]

_STATUS_ICON: dict[str, str] = {
    "running": "🟡",
    "done": "🟢",
    "error": "🔴",
}


def _build_job_card(container, job) -> None:
    icon = _STATUS_ICON.get(job.status, "⚪")
    with container:
        with ui.card().classes("w-full q-mb-sm"):
            ui.label(f"{icon} {job.name}").classes("text-bold")
            ui.label(f"{job.phase} › {job.step}").classes("text-caption")
            ui.label(f"Iniciado: {job.started_at}").classes("text-caption")
            if job.finished_at:
                ui.label(f"Fim: {job.finished_at}").classes("text-caption")
            if job.result:
                ui.label(job.result).classes("text-caption text-italic")
            if job.status == "running":
                ui.button("Cancelar", on_click=lambda j=job: job_registry.cancel_job(j.job_id)).props("flat dense color=negative")


def build_layout(*, page_title: str = "Argos"):
    """Cria header + gavetas e retorna (left_drawer, right_drawer, main_slot)."""

    # ── CSS customizado ───────────────────────────────────────────────────────
    ui.add_head_html("""
    <style>
      :root {
        --db2-ink: #1b232d;
        --db2-bg:  #f2eee7;
        --db2-card: #fffdf8;
        --db2-line: #d9cdbd;
        --db2-accent: #a12e1f;
      }
      .dark body { background: var(--db2-ink); color: var(--db2-bg); }
      .dark .q-card { background: #23303e; border: 1px solid #2e3f50; }
    </style>
    """)

    # ── Gaveta esquerda — navegação ───────────────────────────────────────────
    with ui.left_drawer(top_corner=True, bottom_corner=True).classes("bg-dark") as left_drawer:
        ui.label("Argos").classes("text-h6 q-pa-md text-weight-bold")
        for icon, label, path in _NAV_ITEMS:
            ui.button(f"{icon} {label}", on_click=lambda p=path: ui.navigate.to(p)).props("flat align=left").classes("w-full text-left")

    # ── Gaveta direita — painel de jobs ──────────────────────────────────────
    jobs_container = None

    with ui.right_drawer(top_corner=True, bottom_corner=True, value=False).classes("bg-dark") as right_drawer:
        with ui.row().classes("items-center q-pa-sm"):
            ui.label("Jobs").classes("text-h6 text-weight-bold col-grow")
            ui.button("Limpar finalizados", on_click=lambda: (job_registry.clear_finished(), _refresh_jobs(jobs_container))).props("flat dense size=sm")
        jobs_container = ui.column().classes("w-full q-px-sm")

    def _refresh_jobs(container):
        container.clear()
        all_jobs = job_registry.list_jobs()
        if not all_jobs:
            with container:
                ui.label("Nenhum job registrado.").classes("text-caption text-grey")
        else:
            for job in reversed(all_jobs):
                _build_job_card(container, job)
            # abre gaveta automaticamente se houver job running
            if any(j.status == "running" for j in all_jobs):
                right_drawer.open()

    # polling a cada 2 segundos
    ui.timer(2.0, lambda: _refresh_jobs(jobs_container))
    _refresh_jobs(jobs_container)

    # ── Header ────────────────────────────────────────────────────────────────
    with ui.header(elevated=True).classes("bg-dark items-center q-px-md"):
        ui.button(icon="menu", on_click=left_drawer.toggle).props("flat round dense")
        ui.label(page_title).classes("text-h6 text-weight-bold q-ml-sm col-grow")
        ui.button(icon="work", on_click=right_drawer.toggle).props("flat round dense")

    return left_drawer, right_drawer
