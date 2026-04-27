from __future__ import annotations

import importlib
import sys
from pathlib import Path


def main() -> None:
    """Executa o dashboard Argos via Streamlit com comando unico."""
    stcli = importlib.import_module("streamlit.web.cli")
    sys.argv = _build_streamlit_argv()
    raise SystemExit(stcli.main())


def _build_streamlit_argv() -> list[str]:
    """Monta os argumentos do Streamlit para iniciar src/dashboard/main.py."""
    project_root = Path(__file__).resolve().parent
    app_path = project_root / "src" / "dashboard" / "main.py"
    if not app_path.exists():
        raise FileNotFoundError(f"Arquivo do dashboard nao encontrado: {app_path}")
    return ["streamlit", "run", str(app_path)]


if __name__ == "__main__":
    main()
