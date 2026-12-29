"""The three-card One Stratosphere profile. The server plans groups and prompt passes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write_profile(out, first_shard, ple_shard):
    """Install a local config once. Repacking keeps the operator's edits and learned routes."""
    out = Path(out).absolute()
    dest = out / "server.json"
    if dest.exists():
        return dest
    model = Path(first_shard).absolute()
    args = [
        "--pack", str(out / "pack"),
        "--native", str(model), "--ple-gguf", str(Path(ple_shard).absolute()),
        "--expert-profile", str(ROOT / "terminal/data/expert-profile.bin"),
        "--expert-cache", "auto", "--prefill", "auto",
        "--spec", "4", "--spec-min-p", "0.7", "--mtp", str(out / "mtp/rt"),
        "--max-context", "262144", "--kv", "q4_0", "--ple-io", "ram",
        "--vram-reserve-mib", "620", "--vram-reserve-later-mib", "740",
        "--conversation-cache-mib", "20480", "--conversation-cache-slots", "16",
        "--conversation-cache-min-tokens", "4096",
    ]
    config = {
        "model_name": "Qwen3.8-Flash-Next-IQ3_S",
        "exe": str(ROOT / "build/one-engine"),
        "cwd": str(out),
        "tokenizer": str(out / "pack/tokenizer"),
        "gpu": [0, 1, 2], "gpu_order": "as_given", "layer_split": "17,34",
        "parallel": 16, "drafting": "mtp",
        "expert_profile_save": str(out / "expert-profile.bin"),
        "expert_profile_save_every": 1,
        "answer_room": False, "reasoning_budget_tokens": 0, "repeat_stop_tokens": 0,
        "env": {
            "CUDA_DEVICE_MAX_CONNECTIONS": "32",
            "STRATA_SLOT_KV_POOL_MIB": "7320",
            "STRATA_HC_Q8": "1", "STRATA_CKPT_ASYNC": "1", "STRATA_PARK_CAPTURE": "1",
            "STRATA_CONV_MMAP": "1", "STRATA_GATE_EVICT": "1", "STRATA_GIVEBACK_CHECKS": "1",
            "STRATA_HANDOFF_PIPE": "8", "STRATA_NAN_GUARD": "0",
        },
        "args": args,
    }
    projector = model.with_name("mmproj-Qwen3.8-Flash-Next-BF16.gguf")
    if projector.is_file():
        config["vision"] = {
            "exe": str(ROOT / "build-vision/bin/one-vision"),
            "mmproj": str(projector), "model": str(model),
            "gpu": True, "threads": 12, "max_tokens": 300,
        }
        args.append("--vision")
    with dest.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
        stream.write("\n")
    return dest
