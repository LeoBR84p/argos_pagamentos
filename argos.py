#!/usr/bin/env python
"""Entry point: uv run argos.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from argos.main import run

run()
