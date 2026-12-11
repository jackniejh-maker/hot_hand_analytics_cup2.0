#!/usr/bin/env python3
"""Write ingest/opendata_manifest.json: every data/ file in SkillCorner's
opendata-basketball repository at one commit, with its size and, for Git LFS
files, the SHA-256 and real size from the LFS pointer.

The manifest pins the exact data the project was built on, so remote reads are
reproducible and verifiable. Rerun only to move to a newer commit:

    python Data/build_opendata_manifest.py --ref <commit sha>
"""
import argparse
import json
import os
import sys
import urllib.request

OWNER, REPO = "SkillCorner", "opendata-basketball"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "ingest", "opendata_manifest.json")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "hot-hand-manifest"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="commit SHA to pin")
    a = p.parse_args()
    tree = json.loads(get(f"https://api.github.com/repos/{OWNER}/{REPO}/git/trees/{a.ref}?recursive=1"))
    if tree.get("truncated"):
        sys.exit("Truncated tree listing.")
    files = {}
    for t in tree["tree"]:
        if t["type"] != "blob" or not t["path"].startswith("data/"):
            continue
        entry = {"size": t["size"]}
        if t["path"].endswith(".jsonl.gz"):
            pointer = get(f"https://raw.githubusercontent.com/{OWNER}/{REPO}/{a.ref}/{t['path']}").decode()
            fields = dict(line.split(" ", 1) for line in pointer.splitlines() if " " in line)
            entry["lfs_sha256"] = fields["oid"].split(":", 1)[1]
            entry["lfs_size"] = int(fields["size"])
        files[t["path"]] = entry
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"owner": OWNER, "repo": REPO, "ref": a.ref, "files": files}, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"{len(files)} files -> {OUT}")


if __name__ == "__main__":
    main()
