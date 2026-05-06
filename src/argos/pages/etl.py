"""Página ETL — Extrair (SAP FBL1N), Transformar (parquet) e Gerar Features."""
from __future__ import annotations

from pathlib import Path

from nicegui import ui

from argos._runner import launch_job
from argos.layout import build_layout

_run_script = launch_job

# Caminho absoluto resolvido em relação ao diretório src/, pai de argos/pages/
_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "config.py"


def _read_config_value(key: str) -> str:
    """Lê o valor de uma variável string em config.py por correspondência literal de linha.

    Procura a primeira linha no formato exato `KEY = "valor"` e retorna o valor
    sem aspas. Não usa regex — match de prefixo literal.

    Args:
        key: Nome exato da variável no arquivo config.py.

    Returns:
        Valor string da variável sem aspas, ou string vazia se não encontrado.
    """
    prefix = f'{key} = "'
    for line in _CONFIG_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix) and line.endswith('"'):
            return line[len(prefix):-1]
    return ""


def _write_config_value(key: str, value: str) -> None:
    """Substitui a linha `KEY = "valor"` em config.py por correspondência literal.

    Localiza a primeira linha que começa exatamente com `KEY = "` e a substitui.
    Não usa regex. Levanta ValueError se a linha não for encontrada.

    Args:
        key: Nome exato da variável no arquivo config.py.
        value: Novo valor string a ser gravado (sem aspas).

    Raises:
        FileNotFoundError: Se config.py não existir no caminho esperado.
        ValueError: Se nenhuma linha com o padrão `KEY = "..."` for encontrada.
    """
    if not _CONFIG_PATH.exists():
        raise FileNotFoundError(f"config.py não encontrado em: {_CONFIG_PATH}")
    prefix = f'{key} = "'
    lines = _CONFIG_PATH.read_text(encoding="utf-8").splitlines(keepends=True)
    found = False
    for i, line in enumerate(lines):
        stripped = line.rstrip("\n").rstrip("\r")
        if stripped.startswith(prefix) and stripped.endswith('"'):
            eol = line[len(stripped):]
            lines[i] = f'{prefix}{value}"{eol}'
            found = True
            break
    if not found:
        raise ValueError(f"Linha '{key} = \"...\"' não encontrada em {_CONFIG_PATH}")
    _CONFIG_PATH.write_text("".join(lines), encoding="utf-8")


@ui.page("/etl")
def etl_page() -> None:
    """Renderiza a página ETL com cards de configuração, extração, usuários, BP e features."""
    build_layout(page_title="ETL")
    with ui.column().classes("w-full q-pa-lg gap-md"):
        ui.label("ETL — Extração e Transformação").classes("text-h5 text-weight-bold")
        ui.separator()

        # ── Configurar ────────────────────────────────────────────────────────
        with ui.expansion("Configurar", icon="settings", value=False).classes("w-full"):
            with ui.column().classes("w-full gap-sm"):
                inp_variante = ui.input(
                    label="Variante SAP",
                    value=_read_config_value("VARIANTE"),
                ).classes("w-full")
                with ui.row().classes("w-full gap-sm"):
                    inp_data_de = ui.input(
                        label="Data Lançamento Inicial",
                        value=_read_config_value("DATA_DE"),
                    ).props("type=date").classes("flex-1")
                    inp_data_ate = ui.input(
                        label="Data Lançamento Final",
                        value=_read_config_value("DATA_ATE"),
                    ).props("type=date").classes("flex-1")

                def _salvar_config() -> None:
                    """Grava VARIANTE, DATA_DE e DATA_ATE no config.py."""
                    try:
                        _write_config_value("VARIANTE", inp_variante.value)
                        _write_config_value("DATA_DE", inp_data_de.value)
                        _write_config_value("DATA_ATE", inp_data_ate.value)
                        ui.notify(
                            f"Configurações salvas em {_CONFIG_PATH}",
                            type="positive",
                        )
                    except Exception as exc:  # noqa: BLE001 — exibido ao usuário via notify
                        ui.notify(f"Erro ao salvar: {exc}", type="negative", timeout=0)

                ui.button("Salvar configurações", on_click=_salvar_config).props("color=primary")
                ui.label("* datas limite incluídas").classes("text-caption text-grey-6")

        # ── Extrair ──────────────────────────────────────────────────────────
        with ui.expansion("Extrair — SAP FBL1N", icon="storage", value=True).classes("w-full"):
            ui.markdown("Conecta ao SAP GUI Scripting e exporta o relatório FBL1N para parquet.")
            ui.button(
                "Executar extração SAP",
                on_click=lambda: _run_script("ingestion.py", "ETL", "extrair", "Ingestão SAP FBL1N"),
            ).props("color=primary")

        # ── Usuários SAP ──────────────────────────────────────────────────────
        with ui.expansion("Atualizar Base de Usuários SAP", icon="manage_accounts", value=False).classes("w-full"):
            ui.markdown("Atualiza a base de associação de `userid` com lotação e área/departamento.")
            ui.button(
                "Executar atualização de usuários",
                on_click=lambda: _run_script("base_users.py", "ETL", "usuarios", "Base de Usuários SAP"),
            ).props("color=primary")

        # ── BP ───────────────────────────────────────────────────────────────
        with ui.expansion("Parceiros BP", icon="group", value=False).classes("w-full"):
            ui.markdown("Atualiza a base de parceiros de negócio a partir do SAP.")
            ui.button(
                "Executar atualização BP",
                on_click=lambda: _run_script("base_bp.py", "ETL", "bp", "Base BP"),
            ).props("color=primary")

        # ── Features ─────────────────────────────────────────────────────────
        with ui.expansion("Gerar Features", icon="design_services", value=False).classes("w-full"):
            ui.markdown("Executa o pipeline de feature engineering sobre os dados brutos.")
            ui.button(
                "Gerar features",
                on_click=lambda: _run_script("features.py", "ETL", "features", "Feature Engineering"),
            ).props("color=primary")
