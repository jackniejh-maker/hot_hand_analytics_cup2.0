"""Make the repo importable when a script is run directly (`python scripts/run_x.py`).

Libraries live in ``src/`` and the coach tool in ``coach_tool/`` at the repo root.
Run every script from the repo root so the default ``output/...`` paths resolve.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "src"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
