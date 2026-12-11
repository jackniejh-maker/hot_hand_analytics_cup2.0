#!/usr/bin/env python3
"""Optional: download the data files from https://github.com/SkillCorner/opendata-basketball

The pipeline does not need this. It reads the files straight from GitHub (see
ingest/opendata.py). Download only to work offline; once Data/data/ holds the
files, the pipeline reads them from disk instead.

Uses only the Python standard library.

* Lists every file in the repo with one GitHub API call (git trees, recursive).
* Downloads from raw.githubusercontent.com. Files stored in Git LFS (the
  tracking_data.jsonl.gz files, ~40 MB each) come back as small pointer files
  from there, so they are detected and re-fetched from media.githubusercontent.com.
* LFS downloads are verified against the sha256 recorded in the pointer.
* Files that already exist with the right size are skipped, so reruns resume.

Examples:
    python Data\\download_opendata_basketball.py                # everything under Data/data/
    python Data\\download_opendata_basketball.py --dest ./skillcorner
    python download_opendata_basketball.py --exclude-tracking   # skip the ~400 MB of tracking data
    python download_opendata_basketball.py --all                # whole repo, not just data/
    python download_opendata_basketball.py --dry-run
"""

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

OWNER = "SkillCorner"
REPO = "opendata-basketball"
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
USER_AGENT = "opendata-basketball-downloader"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DEST = os.path.join(PROJECT_ROOT, "Data")


def http_get(url, headers=None, retries=4):
    """GET url and return (status, bytes). Retries on transient errors."""
    req_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=req_headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.status, resp.read()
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


def list_files(ref):
    """Return [{'path', 'size'}] for every blob in the repo at `ref`."""
    url = f"https://api.github.com/repos/{OWNER}/{REPO}/git/trees/{ref}?recursive=1"
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    _, body = http_get(url, headers)
    tree = json.loads(body)
    if tree.get("truncated"):
        sys.exit("GitHub returned a truncated file listing; cannot continue safely.")
    return [{"path": t["path"], "size": t["size"]} for t in tree["tree"] if t["type"] == "blob"]


def parse_lfs_pointer(data):
    """Return (sha256, size) if data is an LFS pointer file, else None."""
    if len(data) > 1024 or not data.startswith(LFS_POINTER_PREFIX):
        return None
    fields = dict(
        line.split(" ", 1) for line in data.decode("utf-8", "replace").splitlines() if " " in line
    )
    oid = fields.get("oid", "")
    if not oid.startswith("sha256:"):
        return None
    return oid.split(":", 1)[1], int(fields["size"])


def download_one(path, ref, dest_root, git_size):
    """Download a single repo file. Returns (path, status, bytes_written)."""
    quoted = urllib.parse.quote(path)
    target = os.path.join(dest_root, *path.split("/"))

    # Skip regular files that already match their git size. LFS files (whose
    # on-disk size differs from the 133-byte pointer) are checked below, after
    # reading the pointer, which holds the real size.
    if os.path.exists(target) and os.path.getsize(target) == git_size and not _looks_like_pointer(target):
        return path, "skipped", 0

    _, data = http_get(f"https://raw.githubusercontent.com/{OWNER}/{REPO}/{ref}/{quoted}")
    pointer = parse_lfs_pointer(data)

    if pointer:
        sha256, size = pointer
        if os.path.exists(target) and os.path.getsize(target) == size:
            return path, "skipped", 0
        data = http_get(f"https://media.githubusercontent.com/media/{OWNER}/{REPO}/{ref}/{quoted}")[1]
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha256:
            raise IOError(f"LFS checksum/size mismatch for {path}")
        status = "downloaded (lfs)"
    else:
        status = "downloaded"

    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, target)
    return path, status, len(data)


def _looks_like_pointer(file_path):
    with open(file_path, "rb") as f:
        return f.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", default=DEFAULT_DEST, help="output directory (default: %(default)s)")
    p.add_argument("--ref", default="main", help="branch, tag or commit (default: %(default)s)")
    p.add_argument("--all", action="store_true", help="download the whole repo, not only data/")
    p.add_argument("--exclude-tracking", action="store_true", help="skip *_tracking_data.jsonl.gz files (LFS, ~40 MB each)")
    p.add_argument("--workers", type=int, default=4, help="parallel downloads (default: %(default)s)")
    p.add_argument("--dry-run", action="store_true", help="list files without downloading")
    args = p.parse_args()

    files = list_files(args.ref)
    if not args.all:
        files = [f for f in files if f["path"].startswith("data/")]
    if args.exclude_tracking:
        files = [f for f in files if "tracking_data" not in f["path"]]
    if not files:
        sys.exit("No files matched.")

    print(f"{len(files)} files to fetch into {os.path.abspath(args.dest)}")
    if args.dry_run:
        for f in files:
            print(f"  {f['path']}")
        return

    failures, total_bytes = [], 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(download_one, f["path"], args.ref, args.dest, f["size"]): f["path"] for f in files}
        for i, fut in enumerate(as_completed(futures), 1):
            path = futures[fut]
            try:
                _, status, n = fut.result()
                total_bytes += n
                print(f"[{i}/{len(files)}] {status}: {path}")
            except Exception as e:  # keep going; report at the end
                failures.append(path)
                print(f"[{i}/{len(files)}] FAILED: {path} ({e})", file=sys.stderr)

    print(f"Done. {total_bytes / 1e6:.1f} MB written, {len(failures)} failed.")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
