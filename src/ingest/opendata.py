"""Read the SkillCorner open basketball data straight from GitHub.

Nobody has to download the data before running the project. Every loader in
the pipeline goes through this module, which serves a file from one of two
places:

* **remote** (the default when ``Data/data`` is empty): the file is fetched
  from SkillCorner's public repository at a pinned commit and held in memory.
  Tracking files (Git LFS, about 40 MB each) are streamed and decompressed line
  by line, so they never touch the disk.
* **local**: the same relative path under ``Data/data`` (for example after
  running ``Data/download_opendata_basketball.py`` to work offline).

``HOT_HAND_DATA`` chooses: ``auto`` (default: local if the files are there,
otherwise remote), ``local`` or ``remote``. ``HOT_HAND_DATA_CACHE`` names an
optional folder in which remote files are kept after the first read; it is off
by default.

Remote files are addressed with paths that start with :data:`REMOTE_ROOT`, so
callers can keep joining and passing paths as before. Every remote file is
checked against its size in ``opendata_manifest.json`` and, for tracking files,
against the SHA-256 recorded by Git LFS.
"""
from __future__ import annotations

import functools
import gzip
import hashlib
import io
import json
import os
import posixpath
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, Iterator, List, Optional

import pandas as pd

OWNER = "SkillCorner"
REPO = "opendata-basketball"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOCAL_ROOT = os.path.join(PROJECT_ROOT, "Data")          # holds data/ as in the repository
MANIFEST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opendata_manifest.json")
REMOTE_ROOT = "skillcorner-opendata://"
USER_AGENT = "hot-hand-pipeline-opendata-reader"


@functools.lru_cache(maxsize=1)
def manifest() -> dict:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def ref() -> str:
    return manifest()["ref"]


def files() -> Dict[str, dict]:
    return manifest()["files"]


def mode() -> str:
    """``local`` or ``remote`` for this process."""
    wanted = os.environ.get("HOT_HAND_DATA", "auto").strip().lower()
    if wanted in ("local", "remote"):
        return wanted
    if wanted != "auto":
        raise ValueError("HOT_HAND_DATA must be auto, local or remote.")
    return "local" if os.path.isfile(os.path.join(LOCAL_ROOT, "data", "matches.json")) else "remote"


def root() -> str:
    """Directory that holds ``data/`` (the repository root) for the current mode."""
    return REMOTE_ROOT if mode() == "remote" else LOCAL_ROOT


def is_remote(path) -> bool:
    return str(path).startswith(REMOTE_ROOT)


def rel(path) -> str:
    """Repository-relative path of a remote path (``data/matches/...``)."""
    tail = str(path)[len(REMOTE_ROOT):].replace("\\", "/")
    tail = posixpath.normpath(tail) if tail else ""
    return "" if tail == "." else tail.lstrip("/")


# ------------------------------------------------------------------ file system

def isfile(path) -> bool:
    if is_remote(path):
        return rel(path) in files()
    return os.path.isfile(path)


def isdir(path) -> bool:
    if is_remote(path):
        prefix = rel(path)
        return prefix == "" or any(p.startswith(prefix + "/") for p in files())
    return os.path.isdir(path)


def getsize(path) -> int:
    if is_remote(path):
        entry = files()[rel(path)]
        return int(entry.get("lfs_size", entry["size"]))
    return os.path.getsize(path)


def walk_files(directory) -> List[str]:
    """Every file under ``directory``, recursively, sorted."""
    if is_remote(directory):
        prefix = rel(directory)
        prefix = prefix + "/" if prefix else ""
        return sorted(REMOTE_ROOT + p for p in files() if p.startswith(prefix))
    out = []
    for current, _, names in os.walk(directory):
        out.extend(os.path.join(current, n) for n in names)
    return sorted(out)


# ------------------------------------------------------------------ fetching

def _url(relpath: str, lfs: bool) -> str:
    quoted = urllib.parse.quote(relpath)
    host = "media.githubusercontent.com/media" if lfs else "raw.githubusercontent.com"
    return f"https://{host}/{OWNER}/{REPO}/{ref()}/{quoted}"


def _urlopen(url: str, retries: int = 4):
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def _cache_path(relpath: str) -> Optional[str]:
    cache = os.environ.get("HOT_HAND_DATA_CACHE")
    if not cache:
        return None
    return os.path.join(cache, ref(), *relpath.split("/"))


def _store(target: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, target)


def _check(relpath: str, data: bytes) -> bytes:
    entry = files()[relpath]
    size = int(entry.get("lfs_size", entry["size"]))
    if len(data) != size:
        raise IOError(f"{relpath}: expected {size} bytes from GitHub, got {len(data)}.")
    if "lfs_sha256" in entry and hashlib.sha256(data).hexdigest() != entry["lfs_sha256"]:
        raise IOError(f"{relpath}: SHA-256 does not match the Git LFS record.")
    return data


@functools.lru_cache(maxsize=48)
def _remote_bytes(relpath: str) -> bytes:
    if relpath not in files():
        raise FileNotFoundError(f"{REMOTE_ROOT}{relpath} is not in the SkillCorner open-data manifest.")
    cached = _cache_path(relpath)
    if cached and os.path.isfile(cached):
        with open(cached, "rb") as f:
            return _check(relpath, f.read())
    with _urlopen(_url(relpath, "lfs_sha256" in files()[relpath])) as resp:
        data = _check(relpath, resp.read())
    if cached:
        _store(cached, data)
    return data


def read_bytes(path) -> bytes:
    if is_remote(path):
        return _remote_bytes(rel(path))
    with open(path, "rb") as f:
        return f.read()


def read_json(path):
    if is_remote(path):
        return json.loads(_remote_bytes(rel(path)).decode("utf-8"))
    with open(path, "r") as f:
        return json.load(f)


def read_csv(path, **kwargs) -> pd.DataFrame:
    if is_remote(path):
        return pd.read_csv(io.BytesIO(_remote_bytes(rel(path))), **kwargs)
    return pd.read_csv(path, **kwargs)


class _HashingReader(io.RawIOBase):
    """Pass-through reader that checks size and SHA-256 once the stream is exhausted."""

    def __init__(self, raw, relpath: str):
        self._raw, self._rel = raw, relpath
        self._hash, self._n = hashlib.sha256(), 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        chunk = self._raw.read(len(buffer))
        if not chunk:
            entry = files()[self._rel]
            if self._n != int(entry["lfs_size"]) or self._hash.hexdigest() != entry["lfs_sha256"]:
                raise IOError(f"{self._rel}: streamed bytes do not match the Git LFS record.")
            return 0
        self._hash.update(chunk)
        self._n += len(chunk)
        buffer[: len(chunk)] = chunk
        return len(chunk)

    def close(self) -> None:
        self._raw.close()
        super().close()


def open_gzip_text(path):
    """Text stream over a ``.jsonl.gz`` file, local or streamed from GitHub."""
    if not is_remote(path):
        return gzip.open(path, "rt", encoding="utf-8")
    relpath = rel(path)
    if relpath not in files():
        raise FileNotFoundError(f"{path} is not in the SkillCorner open-data manifest.")
    cached = _cache_path(relpath)
    if cached:
        if not os.path.isfile(cached):
            _store(cached, _remote_bytes(relpath))
            _remote_bytes.cache_clear()  # do not keep 40 MB per game in memory once it is on disk
        return gzip.open(cached, "rt", encoding="utf-8")
    raw = _HashingReader(_urlopen(_url(relpath, True)), relpath)
    stream = io.BufferedReader(raw, buffer_size=1 << 20)
    return io.TextIOWrapper(gzip.GzipFile(fileobj=stream), encoding="utf-8")


def iter_lines(path) -> Iterator[str]:
    with open_gzip_text(path) as f:
        yield from f
