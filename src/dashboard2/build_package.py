from __future__ import annotations

import shutil
from pathlib import Path

from paths import PROJ_DIR


def main() -> None:
    """Gera pacote zipável do dashboard2 sem dependência de container."""
    build_dashboard_package()


def build_dashboard_package(target_dir: Path | None = None) -> Path:
    """Monta estrutura de distribuição prevista no plano do dashboard."""
    package_dir = target_dir or (PROJ_DIR / "Dashboard_Pagamentos_Package")
    if package_dir.exists():
        shutil.rmtree(package_dir)

    app_dir = package_dir / "app"
    pages_dir = app_dir / "pages"
    manifests_dir = package_dir / "data" / "manifests"
    static_reports_dir = package_dir / "static_reports"
    assets_dir = package_dir / "assets"

    pages_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    static_reports_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "css").mkdir(parents=True, exist_ok=True)
    (assets_dir / "js").mkdir(parents=True, exist_ok=True)
    (assets_dir / "img").mkdir(parents=True, exist_ok=True)

    _write_index_html(package_dir / "index.html")
    _write_readme(package_dir / "README_EXECUCAO.md")
    _write_launch_bat(package_dir / "launch_local.bat")
    _write_launch_sh(package_dir / "launch_local.sh")
    _write_requirements(package_dir / "requirements.txt")
    _write_static_tab_reports(static_reports_dir)

    src_dashboard2 = PROJ_DIR / "src" / "dashboard2"
    shutil.copy2(src_dashboard2 / "app" / "main.py", app_dir / "main.py")
    shutil.copy2(src_dashboard2 / "build_db.py", app_dir / "build_db.py")
    shutil.copy2(src_dashboard2 / "bedrock_client.py", app_dir / "bedrock_client.py")
    shutil.copy2(src_dashboard2 / "component_context.py", app_dir / "component_context.py")
    for page in (src_dashboard2 / "app" / "pages").glob("*.py"):
        shutil.copy2(page, pages_dir / page.name)

    src_duckdb = PROJ_DIR / "data" / "dashboard.duckdb"
    src_manifest = PROJ_DIR / "data" / "manifests" / "data_manifest.json"
    src_health = PROJ_DIR / "static_reports" / "health_check.html"

    if src_duckdb.exists():
        shutil.copy2(src_duckdb, package_dir / "data" / "dashboard.duckdb")
    if src_manifest.exists():
        shutil.copy2(src_manifest, manifests_dir / "data_manifest.json")
    if src_health.exists():
        shutil.copy2(src_health, static_reports_dir / "health_check.html")

    return package_dir


def _write_index_html(path: Path) -> None:
    """Escreve index inicial do pacote com modos de uso local e estático."""
    html = """<!DOCTYPE html>
<html lang=\"pt-BR\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>Dashboard Pagamentos Package</title>
</head>
<body>
  <h1>Dashboard Pagamentos Package</h1>
  <p>Modo Interativo Local: execute launch_local.bat (Windows) ou launch_local.sh (Linux).</p>
  <p>Modo Relatórios Estáticos: abra static_reports/health_check.html no navegador.</p>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _write_readme(path: Path) -> None:
    """Escreve README de execução do pacote."""
    text = """# README_EXECUCAO.md

## Execução interativa local

- Windows: execute `launch_local.bat`
- Linux/macOS: execute `bash launch_local.sh`

## Modo estático

Abra `static_reports/health_check.html` em qualquer navegador.
"""
    path.write_text(text, encoding="utf-8")


def _write_launch_bat(path: Path) -> None:
    """Escreve launcher Windows."""
    bat = """@echo off
setlocal
python -m pip install -r requirements.txt
python app\\build_db.py
streamlit run app\\main.py
"""
    path.write_text(bat, encoding="utf-8")


def _write_launch_sh(path: Path) -> None:
    """Escreve launcher shell para Linux/macOS."""
    sh = """#!/usr/bin/env bash
set -euo pipefail
python -m pip install -r requirements.txt
python app/build_db.py
streamlit run app/main.py
"""
    path.write_text(sh, encoding="utf-8")


def _write_requirements(path: Path) -> None:
    """Escreve requirements mínimos para execução do pacote distribuível."""
    req = """duckdb==1.3.2
pandas==3.0.1
plotly==6.3.1
pyarrow==23.0.1
streamlit==1.49.0
openpyxl==3.1.5
"""
    path.write_text(req, encoding="utf-8")


def _write_static_tab_reports(static_reports_dir: Path) -> None:
    """Escreve relatórios HTML estáticos por aba para modo offline."""
    tabs = [
        ("01_comando", "Comando"),
        ("02_saude_pipeline", "Saúde do Pipeline"),
        ("03_modelos_ensemble", "Modelos e Ensemble"),
        ("04_risco_financeiro", "Risco Financeiro"),
        ("05_drift_estabilidade", "Drift e Estabilidade"),
        ("06_explicabilidade", "Explicabilidade"),
        ("07_ia_casos", "IA - Casos no_doc"),
        ("08_qualidade_cadastral", "Qualidade Cadastral"),
        ("09_pesquisa_score", "Pesquisa e Score"),
        ("10_exportacao", "Exportação e Evidências"),
    ]
    for slug, title in tabs:
        html = f"""<!DOCTYPE html>
<html lang=\"pt-BR\">
<head><meta charset=\"utf-8\"><title>{title}</title></head>
<body>
  <h1>{title}</h1>
  <p>Relatório estático de referência do dashboard2 (modo offline).</p>
  <p>Para exploração interativa, use o modo Streamlit.</p>
</body>
</html>
"""
        (static_reports_dir / f"{slug}.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
