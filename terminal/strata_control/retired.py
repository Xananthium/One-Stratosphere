"""Recognize unsupported DeepSeek configurations before the server starts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

ENGINE_NAMES = ("strata-dsv41", "strata-dsv41.exe")
# Ambiguous names shared with Qwen models are intentionally excluded.
MODEL_NAMES = frozenset({"ist-das-2.00bpw", "ist-das-2.25bpw", "ist-das-1.75bpw", "ista-das-coder", "ud-q8_k_xl",
                         "deepseek-v4.1-flash", "deepseek41", "deepseek"})
TAG = "deepseek-v4.1-flash"
_TOKENIZER_LIMIT = 1 << 20
WHY = {"arch": "arch deepseek41", "engine": "engine strata-dsv41", "tokenizer": "DeepSeek tokenizer",
       "name": "DeepSeek model name"}


def is_name(word: Any) -> bool:
    """A model, size or family name typed or saved for DeepSeek (`--model IST-DAS-2.00bpw`, `--family deepseek41`, a saved choice)."""
    if not isinstance(word, str) or not word.strip():
        return False
    w = word.strip().lower()
    return w in MODEL_NAMES or w.startswith(TAG) or w.startswith("deepseek-v4")


def _tokenizer_pre(cfg: Mapping) -> str | None:
    tok = cfg.get("tokenizer")
    if not isinstance(tok, str) or not tok:
        return None
    try:
        with open(Path(tok) / "tokenizer.json", "rb") as f:
            data = f.read(_TOKENIZER_LIMIT)
        pre = json.loads(data.decode("utf-8")).get("pre")
    except (OSError, ValueError, AttributeError, TypeError):
        return None
    return pre if isinstance(pre, str) else None


def config_reason(cfg: Any) -> str | None:
    """Why a run config is a DeepSeek one ("arch", "engine", "tokenizer", "name"), or None.  Reads the config's fields and, only when it
    names no arch, the first megabyte of its tokenizer.json."""
    if not isinstance(cfg, Mapping):
        return None
    arch = cfg.get("arch")
    if isinstance(arch, str) and arch.strip().lower().startswith("deepseek"):
        return "arch"
    exe = cfg.get("exe")
    if isinstance(exe, str) and re.split(r"[\\/]", exe)[-1].lower() in ENGINE_NAMES:
        return "engine"
    if isinstance(cfg.get("model_name"), str) and is_name(cfg["model_name"]):
        return "name"
    if not arch:
        pre = _tokenizer_pre(cfg)
        if pre and pre.lower().startswith("deepseek"):
            return "tokenizer"
    return None


def server_line(reason: str) -> str:
    return (f"One Stratosphere cannot run this DeepSeek configuration ({WHY.get(reason, reason)}). "
            "The server stopped before changing any model files.")
