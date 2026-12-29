"""Fetch only the pinned Qwen draft tensors. A retry reuses complete, verified tensors."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.request

REVISION = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
BASE = f"https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/{REVISION}/"
MANIFEST = Path(__file__).resolve().parents[1] / "data/mtp-manifest.json"
RANGE_BYTES = 64 << 20


def read_range(shard, start, end, out, digest):
    req = urllib.request.Request(BASE + shard, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=90) as response:
        got = response.headers.get("Content-Range", "")
        match = re.fullmatch(rf"bytes {start}-{end}/([0-9]+)", got)
        if response.status != 206 or not match or int(match[1]) <= end:
            raise ValueError(f"{shard} expected bytes {start}-{end}, got HTTP {response.status} {got}")
        remaining = end - start + 1
        if int(response.headers.get("Content-Length", remaining)) != remaining:
            raise ValueError(f"{shard} length does not match the requested range")
        while remaining:
            data = response.read(min(4 << 20, remaining))
            if not data:
                raise ValueError(f"{shard} ended {remaining} bytes early")
            out.write(data)
            digest.update(data)
            remaining -= len(data)
        if response.read(1):
            raise ValueError(f"{shard} sent more bytes than requested")


def download(tensor, dest):
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=dest.parent) as tmp:
        for start in range(tensor["start"], tensor["end"] + 1, RANGE_BYTES):
            end = min(start + RANGE_BYTES - 1, tensor["end"])
            read_range(tensor["shard"], start, end, tmp, digest)
        if digest.hexdigest() != tensor["sha256"]:
            raise ValueError(f"wrong bytes for {tensor['name']}")
        tmp.flush()
        os.link(tmp.name, dest)  # Publish atomically without replacing an existing file.


def fetch(src, tensors):
    manifest = src / MANIFEST.name
    if manifest.exists() and json.loads(manifest.read_text()) != tensors:
        raise ValueError(f"different MTP manifest at {manifest}, choose another --out")
    (src / "tensors").mkdir(parents=True, exist_ok=True)
    for i, tensor in enumerate(tensors, 1):
        dest = src / tensor["file"]
        print(f"MTP {i}/{len(tensors)}  {tensor['name']}  {tensor['bytes']:,} bytes", flush=True)
        if dest.exists() or dest.is_symlink():
            with dest.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != tensor["sha256"]:
                    raise ValueError(f"wrong bytes at {dest}, move that file aside and retry")
        else:
            download(tensor, dest)
    if not manifest.exists():
        with tempfile.NamedTemporaryFile(dir=src) as tmp:
            tmp.write(json.dumps(tensors, indent=1).encode())
            tmp.flush()
            os.link(tmp.name, manifest)
