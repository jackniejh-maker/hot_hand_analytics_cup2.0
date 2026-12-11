"""Streaming helpers for frame-aligned tracking JSONL files."""
from __future__ import annotations

import json
from typing import Iterator, List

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


def get_frame_window(tracking_data_path: str, center_frame: int, window_frames: int = 25) -> List[dict]:
    """Return every tracking frame with frameIdx in
    [center_frame - window_frames, center_frame + window_frames], i.e. the
    window of raw player/ball positions around a shot (or any other event
    with a `startFrame`).

    At 25fps, window_frames=25 is a +/-1 second window. This is a direct
    frameIdx range filter, per the documented alignment above -- no
    wallClock/gameClock matching is needed since frameIdx already lines up
    with event tables' frame fields.

    NOTE: streams the whole file to find the window. For repeated lookups,
    build a frameIdx -> byte-offset index once per game before calling this
    in a loop over many shots.
    """
    lo, hi = center_frame - window_frames, center_frame + window_frames
    out = []
    for frame in iter_tracking_frames(tracking_data_path):
        if lo <= frame["frameIdx"] <= hi:
            out.append(frame)
        elif frame["frameIdx"] > hi:
            break  # frames are delivered in increasing frameIdx order
    return out
