"""Layout base — gaveta esquerda (nav), gaveta direita (jobs) e topbar flutuante."""
from __future__ import annotations

from nicegui import ui

from argos import jobs as job_registry

_NAV_ITEMS = [
    ("home", "HOME", "/"),
    ("storage", "ETL", "/etl"),
    ("psychology", "TREINO", "/treino"),
    ("track_changes", "SCORE", "/score"),
    ("search", "ANÁLISE", "/analise"),
]

_STATUS_COLOR: dict[str, str] = {
    "running": "#0095ff",
    "done": "#00d4aa",
    "error": "#ff4466",
    "cancelled": "#ffaa00",
}


def _job_color(job) -> str:
    """Retorna cor de acento baseada no status; distingue cancelamento por usuário."""
    if job.status == "error" and "cancelado pelo usuário" in (job.result or ""):
        return _STATUS_COLOR["cancelled"]
    return _STATUS_COLOR.get(job.status, "#8899aa")


def _job_icon(job) -> str:  # noqa: ARG001 — mantido para compatibilidade
    """Retorna sempre 'circle'; cor definida por _job_color()."""
    return "circle"

_ARGOS_HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;500;600;700&family=Inter:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
/* ── CSS Variables — dark (padrão) ─────────────────────────────────────── */
:root {
  --argos-bg-deep: #0a0e1a;
  --argos-bg-surface: #0d1117;
  --argos-bg-card: #0d1a2e;
  --argos-expansion-grad-a: #0d1a2e;
  --argos-expansion-grad-b: #0a1628;
  --argos-table-th-bg: #0d1a2e;
  --argos-accent-teal: #00d4aa;
  --argos-accent-blue: #0095ff;
  --argos-accent-purple: #7c3aed;
  --argos-text-primary: #e2f0ff;
  --argos-text-secondary: #8899aa;
  --argos-text-accent: #00d4aa;
  --argos-border: #1a3a5c;
  --argos-border-accent: #00d4aa44;
  --argos-glow-teal: 0 0 20px #00d4aa33;
  --argos-glow-blue: 0 0 20px #0095ff33;
}

/* ── CSS Variables — light ──────────────────────────────────────────────── */
body.body--light {
  --argos-bg-deep: #eef2f8;
  --argos-bg-surface: #f5f8fc;
  --argos-bg-card: #e4edf8;
  --argos-expansion-grad-a: #d8e6f6;
  --argos-expansion-grad-b: #cddff2;
  --argos-table-th-bg: #d0dfef;
  --argos-accent-teal: #00796b;
  --argos-accent-blue: #1565c0;
  --argos-accent-purple: #5b21b6;
  --argos-text-primary: #1a2332;
  --argos-text-secondary: #4a5e72;
  --argos-text-accent: #00796b;
  --argos-border: #b8cde0;
  --argos-border-accent: #00796b44;
  --argos-glow-teal: 0 0 8px #00796b1a;
  --argos-glow-blue: 0 0 8px #1565c01a;
}

/* ── Tipografia e body ─────────────────────────────────────────────────── */
body, .q-layout {
  font-family: 'Inter', sans-serif !important;
  background-color: var(--argos-bg-deep) !important;
  color: var(--argos-text-primary) !important;
}

h1, h2, h3, h4, h5, h6,
.text-h1, .text-h2, .text-h3, .text-h4, .text-h5, .text-h6 {
  font-family: 'Rajdhani', sans-serif !important;
  letter-spacing: 0.05em !important;
  text-transform: uppercase !important;
}

.argos-page-title {
  font-family: 'Rajdhani', sans-serif;
  font-size: 1.6rem;
  font-weight: 700;
  color: var(--argos-text-accent);
  text-transform: uppercase;
  letter-spacing: 0.1em;
  border-left: 3px solid var(--argos-accent-teal);
  padding-left: 12px;
}

/* ── Fix overflow-x horizontal scroll ─────────────────────────────────── */
body, .q-layout {
  overflow-x: hidden !important;
  max-width: 100vw;
}

/* Garante que drawers respeitem as variáveis de tema em ambos os modos */
body.body--dark .q-drawer,
body.body--dark .q-drawer--right {
  background: var(--argos-bg-surface) !important;
}
body.body--light .q-drawer,
body.body--light .q-drawer--right {
  background: var(--argos-bg-surface) !important;
  border-right-color: var(--argos-border) !important;
  border-left-color: var(--argos-border) !important;
}
body.body--light .q-page-container,
body.body--light .q-page {
  background: var(--argos-bg-deep) !important;
  color: var(--argos-text-primary) !important;
}
body.body--light .argos-topbar {
  background: var(--argos-bg-surface) !important;
  border-bottom-color: var(--argos-border) !important;
  box-shadow: 0 2px 8px #00000018 !important;
}

/* Drawer não gera scroll horizontal e começa abaixo da topbar */
.q-drawer {
  z-index: 9000 !important;
  overflow-x: hidden !important;
}
.q-drawer .q-drawer__content {
  overflow-x: hidden !important;
  padding-top: 44px;
  box-sizing: border-box;
}

/* ── Topbar flutuante (substitui ui.header) ────────────────────────────── */
.argos-topbar {
  position: fixed;
  top: 0;
  left: 0;
  right: 0;
  height: 44px;
  z-index: 9999;
  display: flex;
  align-items: center;
  padding: 0 12px;
  gap: 4px;
  background: var(--argos-bg-surface);
  border-bottom: 1px solid var(--argos-border);
  box-shadow: 0 4px 20px #00000080;
}

.argos-topbar::before {
  content: '';
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 1px;
  background: linear-gradient(90deg, transparent, var(--argos-accent-teal), transparent);
  opacity: 0.6;
}

/* ── Sidebar esquerda ──────────────────────────────────────────────────── */
.q-drawer {
  background: var(--argos-bg-surface) !important;
  border-right: 1px solid var(--argos-border) !important;
  box-shadow: 4px 0 20px #00000060 !important;
  /* z-index e overflow-x definidos na seção Fix overflow-x acima */
}

.argos-nav-label {
  font-size: 0.65rem;
  font-weight: 600;
  color: var(--argos-text-secondary);
  letter-spacing: 0.2em;
  text-transform: uppercase;
  padding: 16px 12px 8px 12px;
  display: block;
}

.q-drawer .q-btn--rectangle {
  background: transparent !important;
  color: var(--argos-text-secondary) !important;
  border-radius: 8px !important;
  margin: 2px 8px !important;
  width: calc(100% - 16px) !important;
  border: 1px solid transparent !important;
  transition: all 0.2s ease !important;
  font-family: 'Inter', sans-serif !important;
  font-size: 0.85rem !important;
  letter-spacing: 0.03em !important;
}

.q-drawer .q-btn--rectangle:hover {
  background: #00d4aa11 !important;
  color: var(--argos-accent-teal) !important;
  border-color: var(--argos-border-accent) !important;
  box-shadow: var(--argos-glow-teal) !important;
}

.q-drawer .q-btn--rectangle.argos-nav-active {
  background: #00d4aa15 !important;
  color: var(--argos-accent-teal) !important;
  border-color: var(--argos-accent-teal) !important;
  box-shadow: var(--argos-glow-teal), inset 0 0 10px #00d4aa08 !important;
}

.q-drawer .q-separator {
  background: var(--argos-border) !important;
  margin: 8px 16px !important;
}

/* ── Painel de jobs (gaveta direita) ───────────────────────────────────── */
.q-drawer--right {
  background: var(--argos-bg-surface) !important;
  border-left: 1px solid var(--argos-border) !important;
  border-right: none !important;
  box-shadow: -4px 0 20px #00000060 !important;
}

.q-drawer--right .text-h6 {
  font-family: 'Rajdhani', sans-serif !important;
  color: var(--argos-accent-teal) !important;
  letter-spacing: 0.1em !important;
  text-transform: uppercase !important;
}

.q-drawer--right .nicegui-label {
  color: var(--argos-text-secondary) !important;
  font-style: italic !important;
  font-size: 0.8rem !important;
}

/* ── Área principal de conteúdo ────────────────────────────────────────── */
.q-page-container {
  background: var(--argos-bg-deep) !important;
}

.q-page {
  padding: 68px 28px 24px 28px !important;
  min-height: 100vh;
}

.text-h4.text-weight-bold,
.text-h5.text-weight-bold {
  font-family: 'Rajdhani', sans-serif !important;
  font-weight: 700 !important;
  color: var(--argos-text-primary) !important;
  text-transform: uppercase !important;
  letter-spacing: 0.08em !important;
  margin-bottom: 4px !important;
}

/* ── Expansion items ───────────────────────────────────────────────────── */
.nicegui-expansion.w-full {
  background: var(--argos-bg-card) !important;
  border: 1px solid var(--argos-border) !important;
  border-radius: 8px !important;
  margin-bottom: 12px !important;
  overflow: hidden !important;
  transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}

.nicegui-expansion.w-full:hover {
  border-color: var(--argos-border-accent) !important;
  box-shadow: var(--argos-glow-teal) !important;
}

.nicegui-expansion .q-item {
  background: linear-gradient(90deg, var(--argos-expansion-grad-a) 0%, var(--argos-expansion-grad-b) 100%) !important;
  border-bottom: 1px solid var(--argos-border) !important;
  padding: 12px 16px !important;
  min-height: 52px !important;
}

.nicegui-expansion .q-item .q-item__section--avatar,
.nicegui-expansion .q-item .q-icon {
  color: var(--argos-accent-teal) !important;
}

.nicegui-expansion .q-item .q-item__label {
  font-family: 'Rajdhani', sans-serif !important;
  font-size: 1rem !important;
  font-weight: 600 !important;
  color: var(--argos-accent-teal) !important;
  letter-spacing: 0.05em !important;
  text-transform: uppercase !important;
}

.nicegui-expansion .q-expansion-item__toggle-icon {
  color: var(--argos-accent-teal) !important;
}

.nicegui-expansion .q-expansion-item__content {
  background: var(--argos-bg-card) !important;
  padding: 16px 20px !important;
}

.nicegui-expansion .q-expansion-item__content p,
.nicegui-expansion .q-expansion-item__content .nicegui-label {
  color: var(--argos-text-secondary) !important;
  font-size: 0.85rem !important;
  margin-bottom: 16px !important;
  line-height: 1.5 !important;
}

/* ── Botões de ação ────────────────────────────────────────────────────── */
.q-page .q-btn--rectangle:not(.q-drawer .q-btn--rectangle) {
  background: transparent !important;
  border: 1px solid var(--argos-accent-teal) !important;
  color: var(--argos-accent-teal) !important;
  border-radius: 4px !important;
  font-family: 'Rajdhani', sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.8rem !important;
  letter-spacing: 0.12em !important;
  text-transform: uppercase !important;
  padding: 8px 20px !important;
  transition: all 0.2s ease !important;
}

.q-page .q-btn--rectangle:not(.q-drawer .q-btn--rectangle):hover {
  background: var(--argos-accent-teal) !important;
  color: var(--argos-bg-deep) !important;
  box-shadow: 0 0 20px var(--argos-accent-teal), 0 0 40px #00d4aa22 !important;
}

.argos-btn-primary {
  background: linear-gradient(135deg, #00d4aa22, #00d4aa11) !important;
  border: 1px solid var(--argos-accent-teal) !important;
  color: var(--argos-accent-teal) !important;
  box-shadow: var(--argos-glow-teal) !important;
}

/* ── Tabelas ───────────────────────────────────────────────────────────── */
.q-page table {
  width: 100% !important;
  border-collapse: collapse !important;
  border: 1px solid var(--argos-border) !important;
  border-radius: 8px !important;
  overflow: hidden !important;
  margin: 16px 0 !important;
}

.q-page table th {
  background: var(--argos-table-th-bg) !important;
  color: var(--argos-accent-teal) !important;
  font-family: 'Rajdhani', sans-serif !important;
  font-size: 0.75rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.15em !important;
  text-transform: uppercase !important;
  padding: 12px 16px !important;
  border-bottom: 1px solid var(--argos-border) !important;
}

.q-page table td {
  padding: 10px 16px !important;
  border-bottom: 1px solid var(--argos-border) !important;
  color: var(--argos-text-primary) !important;
  font-size: 0.85rem !important;
}

.q-page table tr:hover td {
  background: #00d4aa08 !important;
}

.q-page table tr:last-child td {
  border-bottom: none !important;
}

/* ── Cards genéricos ───────────────────────────────────────────────────── */
.q-card {
  background: var(--argos-bg-card) !important;
  border: 1px solid var(--argos-border) !important;
  color: var(--argos-text-primary) !important;
}

.argos-job-card {
  background: var(--argos-bg-card) !important;
  border: 1px solid var(--argos-border) !important;
  border-radius: 6px !important;
}

/* ── Separadores ───────────────────────────────────────────────────────── */
.q-separator {
  background: var(--argos-border) !important;
}

/* ── Scrollbar ─────────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: var(--argos-bg-surface); }
::-webkit-scrollbar-thumb { background: var(--argos-accent-teal); border-radius: 2px; }
::-webkit-scrollbar-thumb:hover { background: var(--argos-accent-teal); box-shadow: 0 0 6px var(--argos-accent-teal); }
</style>
"""

_ARGOS_QUASAR_SCRIPT = """
<script>
function _argosApplyThemeColors() {
  const light = document.body.classList.contains('body--light');
  const r = document.documentElement;
  r.style.setProperty('--q-primary',   light ? '#00796b' : '#00d4aa');
  r.style.setProperty('--q-secondary', light ? '#1565c0' : '#0095ff');
  r.style.setProperty('--q-dark',      '#0d1117');
  r.style.setProperty('--q-accent',    light ? '#5b21b6' : '#7c3aed');
  r.style.setProperty('--q-positive',  light ? '#00796b' : '#00d4aa');
  r.style.setProperty('--q-negative',  '#ff4466');
  r.style.setProperty('--q-warning',   '#dd8800');
  r.style.setProperty('--q-info',      light ? '#1565c0' : '#0095ff');
}
document.addEventListener('DOMContentLoaded', _argosApplyThemeColors);
const _argosThemeObserver = new MutationObserver(_argosApplyThemeColors);
_argosThemeObserver.observe(document.body, { attributes: true, attributeFilter: ['class'] });
</script>
"""


def _build_job_card(container, job) -> None:
    """Renderiza card de job no painel direito com estilo Argos."""
    color = _job_color(job)
    icon = _job_icon(job)
    with container:
        with ui.card().classes("w-full q-mb-sm argos-job-card"):
            with ui.row().classes("items-center"):
                ui.icon(icon).style(f"color: {color}; font-size: 0.7rem;")
                ui.label(job.name).classes("text-bold q-ml-xs").style(
                    "color: var(--argos-text-primary); font-family: 'Rajdhani', sans-serif; letter-spacing: 0.05em;"
                )
            ui.label(f"{job.phase} › {job.step}").classes("text-caption").style(
                "color: var(--argos-text-secondary);"
            )
            ui.label(f"Iniciado: {job.started_at}").classes("text-caption").style(
                "color: var(--argos-text-secondary);"
            )
            if job.finished_at:
                ui.label(f"Fim: {job.finished_at}").classes("text-caption").style(
                    "color: var(--argos-text-secondary);"
                )
            if job.step_total > 0:
                progress_val = job.step_current / job.step_total
                step_label = (
                    f"Etapa {job.step_current}/{job.step_total}"
                    if job.status == "running"
                    else f"Interrompido na etapa {job.step_current}/{job.step_total}"
                )
                ui.linear_progress(value=progress_val, color=color).style("margin: 4px 0;")
                ui.label(step_label).classes("text-caption").style(
                    f"color: {color}; font-size: 0.7rem;"
                )
            if job.result:
                ui.label(job.result).classes("text-caption text-italic").style(
                    "color: var(--argos-text-secondary);"
                )
            if job.status == "running":
                ui.button(
                    "Cancelar",
                    on_click=lambda j=job: job_registry.cancel_job(j.job_id),
                ).props("flat dense").style("color: #ff4466;")


def build_layout(*, page_title: str = "Argos") -> tuple:
    """Cria gavetas de navegação/jobs e topbar flutuante; retorna (left_drawer, right_drawer)."""

    # ── Injeção de CSS e scripts globais ─────────────────────────────────────
    ui.add_head_html(_ARGOS_HEAD)
    ui.add_head_html(_ARGOS_QUASAR_SCRIPT)

    # ── Gaveta esquerda — navegação ───────────────────────────────────────────
    with ui.left_drawer(top_corner=True, bottom_corner=True) as left_drawer:
        with ui.column().classes("q-pt-md q-pb-xs"):
            ui.label("ARGOS").style(
                "color: var(--argos-accent-teal); font-family: 'Rajdhani', sans-serif; "
                "font-size: 1.4rem; font-weight: 700; letter-spacing: 0.15em; "
                "padding: 0 12px;"
            )
            ui.label("MONITORAMENTO CONTÍNUO").style(
                "font-size: 0.55rem; color: var(--argos-text-secondary); "
                "letter-spacing: 0.2em; padding: 0 12px; margin-top: -4px;"
            )
        ui.separator()
        ui.label("NAVEGAÇÃO").classes("argos-nav-label")
        for icon_name, label, path in _NAV_ITEMS:
            ui.button(label, icon=icon_name, on_click=lambda p=path: ui.navigate.to(p)).props(
                "flat align=left"
            ).classes("w-full text-left")
        ui.separator()
        ui.label("CONTROLE").classes("argos-nav-label")
        ui.button("JOBS", icon="work", on_click=lambda: ui.navigate.to("/jobs")).props(
            "flat align=left"
        ).classes("w-full text-left")
        ui.space()
        ui.separator()
        ui.label("TORRE DE CONTROLE ARGOS").style(
            "font-size: 0.6rem; color: var(--argos-text-secondary); "
            "letter-spacing: 0.15em; padding: 4px 12px 0 12px; "
            "font-family: 'Rajdhani', sans-serif;"
        )
        ui.label("MONITORAMENTO CONTÍNUO  •  DETECÇÃO DE SITUAÇÕES ATÍPICAS").style(
            "font-size: 0.55rem; color: var(--argos-text-secondary); "
            "letter-spacing: 0.1em; padding: 0 12px 8px 12px; "
            "font-family: 'Rajdhani', sans-serif;"
        )

    # ── Gaveta direita — painel de jobs (overlay: não empurra layout) ─────────
    jobs_container = None

    with ui.right_drawer(top_corner=True, bottom_corner=True, value=False).props("overlay") as right_drawer:
        with ui.row().classes("items-center q-pa-sm"):
            ui.label("Jobs").classes("text-h6 text-weight-bold col-grow")
            ui.button(
                "Limpar finalizados",
                on_click=lambda: (job_registry.clear_finished(), _refresh_jobs(jobs_container)),
            ).props("flat dense size=sm")
        jobs_container = ui.column().classes("w-full q-px-sm")

    def _refresh_jobs(container) -> None:
        container.clear()
        all_jobs = job_registry.list_jobs()
        if not all_jobs:
            with container:
                ui.label("Nenhum job registrado.").classes("text-caption text-grey")
        else:
            for job in reversed(all_jobs):
                _build_job_card(container, job)
            # não abre gaveta automaticamente: usuário controla via botão na topbar

    def _safe_refresh() -> None:
        """Atualiza painel de jobs ignorando TimeoutError quando o cliente ainda não está conectado."""
        try:
            _refresh_jobs(jobs_container)
        except TimeoutError:
            # TimeoutError esperado quando o browser ainda não concluiu a conexão WebSocket
            pass

    ui.timer(2.0, _safe_refresh)
    _refresh_jobs(jobs_container)

    # ── Topbar flutuante (substitui ui.header) ────────────────────────────────
    dark_mode = ui.dark_mode()

    def _toggle_theme() -> None:
        # dark_mode.value: True=dark, False=light, None=herda global (dark=True em ui.run)
        if dark_mode.value is False:
            dark_mode.enable()
            theme_btn.props("icon=light_mode")  # sol: clique volta para dark
        else:
            dark_mode.disable()
            theme_btn.props("icon=dark_mode")   # lua: clique volta para dark

    with ui.element("div").classes("argos-topbar"):
        ui.button(icon="menu", on_click=left_drawer.toggle).props("flat round dense").style(
            "color: var(--argos-text-secondary);"
        )
        ui.label(page_title).style(
            "color: var(--argos-accent-teal); font-family: 'Rajdhani', sans-serif; "
            "font-size: 1rem; font-weight: 700; letter-spacing: 0.12em; "
            "text-transform: uppercase; flex: 1; padding-left: 8px;"
        )
        initial_icon = "dark_mode" if dark_mode.value is False else "light_mode"
        theme_btn = ui.button(icon=initial_icon, on_click=_toggle_theme).props("flat round dense").style(
            "color: var(--argos-text-secondary);"
        )
        ui.button(icon="work", on_click=right_drawer.toggle).props("flat round dense").style(
            "color: var(--argos-accent-teal); border: 1px solid var(--argos-border); border-radius: 6px;"
        )

    return left_drawer, right_drawer
