"""One Stratosphere profiles for two or three RTX 3090s. The server plans groups and prompt passes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write_profile(out, first_shard, ple_shard, cards=3):
    """Install a local config once. Repacking keeps the operator's edits and learned routes."""
    out = Path(out).absolute()
    slots = {2: 10, 3: 16}[cards]
    dest = out / ("server-2x3090.json" if cards == 2 else "server.json")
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
        "--conversation-cache-mib", "20480", "--conversation-cache-slots", str(slots),
        "--conversation-cache-min-tokens", "4096",
    ]
    config = {
        "model_name": "Qwen3.8-Flash-Next-IQ3_S",
        "exe": str(ROOT / "build/one-engine"),
        "cwd": str(out),
        "tokenizer": str(out / "pack/tokenizer"),
        "gpu": list(range(cards)), "gpu_order": "as_given",
        "layer_split": "auto" if cards == 2 else "17,34",
        "parallel": slots, "drafting": "mtp", "anthropic_thinking": "on_request",
        "expert_profile_save": str(out / ("expert-profile-2x3090.bin" if cards == 2 else "expert-profile.bin")),
        "expert_profile_save_every": 1,
        "answer_room": False, "reasoning_budget_tokens": 0, "repeat_stop_tokens": 0,
        "env": {
            "STRATA_SELECT_TWO_PASS": "1", "STRATA_SELECT_TWO_PASS_MIN": "8192",
            "STRATA_SELECT_TWO_PASS_MIN_BATCHES": "8", "STRATA_SELECT_GEOMETRY": "1",
            "STRATA_SELECT_COMPACT": "1", "STRATA_SELECT_LEARNED": "1",
            "STRATA_SELECT_PROFILE": str(out / f"select-{cards}x3090"),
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
