"""Coach-facing defensive-response tool.

The library packages live in ../src; make them importable when the tool is run
from the repo root (python -m coach_tool.report, streamlit run coach_tool/app.py).
"""
import os as _os
import sys as _sys

_SRC = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src")
if _SRC not in _sys.path:
    _sys.path.insert(0, _SRC)
