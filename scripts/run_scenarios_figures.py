"""Rebuild scenario stage figures from saved CSV outputs."""
from __future__ import annotations
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)

import argparse
import os
from typing import Optional, Sequence

from scenarios.coverage import OUTPUT_DIR
from scenarios.figures import write_figures


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    paths = write_figures(os.path.abspath(args.output_dir))
    for name, path in paths.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
