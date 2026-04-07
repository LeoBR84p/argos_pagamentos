from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dashboard2.app.main import main as app_main

def main() -> None:
    """Delega execução para a aplicação modular do dashboard2."""
    app_main()


if __name__ == "__main__":
    main()
