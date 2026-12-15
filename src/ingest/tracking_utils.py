"""Streaming helpers for frame-aligned tracking JSONL files."""
from __future__ import annotations

import json
from typing import Iterator

from . import opendata


def iter_tracking_frames(tracking_data_path: str) -> Iterator[dict]:
    """Yield frame dicts from a {gameId}_tracking_data.jsonl.gz file, one at
    a time (the file can be large -- one line per frame at 25fps for an
    entire game -- so this streams rather than loading it all into memory).
    """
    with opendata.open_gzip_text(tracking_data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
