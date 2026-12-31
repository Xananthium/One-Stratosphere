"""Prepare Qwen3.8-Flash-Next GSQ-RCO IQ3_S files for One Stratosphere."""
import argparse
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import fetch_mtp
from gguf_reader import GGUFFile
from one_profile import write_profile

TOOLS = Path(__file__).resolve().parent
VOCAB = TOOLS.parent / "data" / "draft_vocab.bin"
MODEL = {
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf": 54817524224,
    "Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf": 28800138432,
}
PACK = {"dense.bin": 1538035200, "experts.bin": 50292326400}
RUNTIME = {"dense.bin": 116099072, "experts.bin": 707788800, "dense.txt": 1851}
# mtp_pack.py's source fingerprint for Qwen/Qwen3.8-Flash-Next at de4b8e4d43b9.
MTP_SOURCE = "4ef372235caf4a756be32c0c62856c251d24df3d785a0c7a9e8c7181e27a6e8c"


def run(tool, *args):
    subprocess.run([sys.executable, "-B", str(TOOLS / tool), *map(str, args)], check=True)


def check_sizes(folder, sizes):
    for name, size in sizes.items():
        path = folder / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"expected {path} ({size:,} bytes)")


def check_pack(pack):
    check_sizes(pack, PACK)
    info = json.loads((pack / "experts.bin.src.json").read_text())
    layout = hashlib.sha256((pack / "native_experts.txt").read_bytes()).hexdigest()
    if (info["shards"] != [{"name": k, "size": v} for k, v in MODEL.items()]
            or info["native_experts_sha256"] != layout or info["bytes"] != PACK["experts.bin"]):
        raise ValueError(f"{pack} does not match the IQ3_S shards")
    tokenizer = ("vocab.json", "tokenizer.json", "token_type.json", "merges.txt", "chat_template.jinja")
    if not (pack / "index.txt").is_file() or not all((pack / "tokenizer" / name).is_file() for name in tokenizer):
        raise ValueError(f"incomplete pack at {pack}")


def check_source(src, *, fetch=False):
    # An incomplete range download can have the expected length and still produce a useless draft layer.
    manifest = fetch_mtp.MANIFEST if fetch else src / "mtp-manifest.json"
    tensors = json.loads(manifest.read_text())
    hashes = {t["name"]: t["sha256"] for t in tensors}
    source = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if len(tensors) != len(hashes) or source != MTP_SOURCE:
        raise ValueError("expected the 31 Qwen3.8-Flash-Next BF16 MTP tensors")
    if fetch:
        return fetch_mtp.fetch(src, tensors)
    for t in tensors:
        with (src / t["file"]).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != t["sha256"]:
                raise ValueError(f"wrong bytes for {t['name']}")


def prepare_mtp(src, rt):
    if src is not None and not src.is_dir() and not src.is_file():
        raise ValueError(f"missing MTP input {src}")
    if src is not None and (src / "rt/experts.bin").is_file():
        src = src / "rt"
    ready = src is not None and (src / "experts.bin").is_file()
    if rt.exists() or rt.is_symlink():
        check_sizes(rt, RUNTIME)
        if (rt / "draft_vocab.bin").read_bytes() != VOCAB.read_bytes() or (
                ready and any(not (rt / name).samefile(src / name) for name in RUNTIME)):
            raise ValueError(f"different draft runtime at {rt}, choose another --out")
        return
    rt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=rt.parent) as tmp:
        stage = Path(tmp) / "rt"
        if ready:
            check_sizes(src, RUNTIME)
            stage.mkdir()
            for name in RUNTIME:
                (stage / name).symlink_to(src / name)
        else:
            gguf = src
            if src is None or src.is_dir():
                source = src or rt.parent / "source"
                check_source(source, fetch=src is None)
                gguf = Path(tmp) / "mtp-q2_0.gguf"
                run("mtp_pack.py", "--src", source, "--experts", "q2_0", "--out", gguf)
            else:
                meta = GGUFFile(src).metadata
                if meta.get("strata.mtp.expert_format") != "q2_0" or meta.get("strata.mtp.source_sha256") != MTP_SOURCE:
                    raise ValueError(f"expected a Qwen3.8-Flash-Next Q2_0 MTP GGUF at {src}")
            run("mtp_rt.py", "--gguf", gguf, "--out", stage)
            check_sizes(stage, RUNTIME)
        shutil.copyfile(VOCAB, stage / "draft_vocab.bin")
        stage.rename(rt)


def prepare(model, mtp, out, cards=3):
    # Preserve split filenames even when a snapshot uses symlinks to hash-named blobs.
    folder = model if model.is_dir() else model.parent
    first, ple = (folder / name for name in MODEL)
    if model not in (folder, first):
        raise ValueError(f"pass the model directory or its first shard {first.name}")
    check_sizes(folder, MODEL)
    if not any(t.name == "per_layer_token_embd.weight" for t in GGUFFile(ple).tensors):
        raise ValueError(f"missing PLE table in {ple}")
    pack = out / "pack"
    reuse = pack.exists() or pack.is_symlink()
    if reuse:
        check_pack(pack)
    prepare_mtp(mtp, out / "mtp" / "rt")
    if not reuse:
        # iq_pack resumes completed layers here after an interruption.
        partial = out / "pack.partial"
        if partial.is_symlink():
            raise ValueError(f"refusing to pack through a symlink at {partial}")
        run("iq_pack.py", "--gguf", first, "--out", partial, "--experts-bin")
        check_pack(partial)
        partial.rename(pack)
    profile = write_profile(out, first, ple, cards=cards)
    print(f"Server profile at {profile}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="one-stratosphere prepare", description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, type=Path, help="GGUF directory or first shard")
    draft = parser.add_mutually_exclusive_group(required=True)
    draft.add_argument("--mtp", type=Path, help="local BF16 tensor folder, Q2_0 MTP GGUF or runtime folder")
    draft.add_argument("--fetch-mtp", action="store_true", help="fetch 31 draft tensors from Hugging Face (5.21 GB)")
    parser.add_argument("--cards", type=int, choices=(2, 3), default=3,
                        help="RTX 3090 profile: 2 (experimental) or 3 (default)")
    parser.add_argument("--out", type=Path, default=TOOLS.parents[1] / "models/iq3_s", help="default: models/iq3_s")
    args = parser.parse_args(argv)
    try:
        mtp = None if args.fetch_mtp else args.mtp.expanduser().absolute()
        prepare(args.model.expanduser().absolute(), mtp, args.out.expanduser().absolute(), cards=args.cards)
    except (ValueError, OSError, HTTPException, KeyError, TypeError, subprocess.CalledProcessError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
