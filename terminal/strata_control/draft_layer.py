"""Compatibility for profiles that saved the old MTP switch."""
from __future__ import annotations

from typing import Any

from strata_control import drafting


def is_off(cfg: dict[str, Any] | None) -> bool:
    return isinstance(cfg, dict) and drafting.config_mode(cfg) == "off"


def strip(args: list[Any]) -> tuple[list[str], list[str]]:
    """Remove drafter arguments while keeping the prefix lookup window."""
    out = drafting.strip_drafters(args)
    flags = drafting.DRAFT_FLAGS.keys() | drafting.MTP_ONLY_FLAGS.keys()
    removed = [arg for arg in args if isinstance(arg, str) and arg in flags]
    return out, removed


def apply(cfg: dict[str, Any]) -> list[str]:
    """Migrate a saved MTP switch and remove arguments for drafters that were turned off."""
    mode = drafting.config_mode(cfg)
    if "mtp" in cfg:
        cfg["drafting"] = mode
        del cfg["mtp"]
    if mode != "off" or not isinstance(cfg.get("args"), list):
        return []
    cfg["args"], removed = strip(cfg["args"])
    return removed
