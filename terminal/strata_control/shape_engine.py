"""Resolve local engine packages compiled for a specific model geometry.

For example, component:strata-q4-lite resolves under shapes/q4_lite/engine/.
Each shape keeps its own packages separate from the default engine.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from strata_control import engine_component as ec

DIR = "shapes"
FAMILY_PREFIX = "qwen4exp_"
SHAPE_RE = re.compile(r"[a-z][a-z0-9_]{1,21}[a-z0-9]")                    # q4_lite, q4_mid: the geometry header's name (include/strata/core/geometries/<name>.hpp)
#: component ids that already mean something else; a shape never becomes one of them
RESERVED = frozenset({"strata-engine", "strata-dsv41", "strata-control", "strata-vision", "strata-device", "strata-terminal", "strata-app", "strata-drafter"})
NO_SHAPE_ANSWER = "it does not say which model shape it was built for"


def shown(shape: str, title: str | None = None) -> str:
    return title.strip() if isinstance(title, str) and title.strip() else shape


def valid(shape) -> bool:
    """Is this a valid model shape name?"""
    return isinstance(shape, str) and bool(SHAPE_RE.fullmatch(shape)) and "__" not in shape and component_id(shape) not in RESERVED


def component_id(shape: str) -> str:
    """``q4_lite`` -> ``strata-q4-lite``."""
    return "strata-" + str(shape).replace("_", "-")


def shape_of_component(component: str) -> str | None:
    """``strata-q4-lite`` -> ``q4_lite``; None for anything that is not a shape's component (``strata-engine`` included)."""
    if not isinstance(component, str) or not component.startswith("strata-"):
        return None
    shape = component[len("strata-"):].replace("-", "_")
    return shape if valid(shape) and component_id(shape) == component else None


def family_of(shape: str) -> str:
    """Map q4_lite to the model family qwen4exp_q4_lite."""
    return FAMILY_PREFIX + shape


def shape_of_family(family) -> str | None:
    """``qwen4exp_q4_lite`` -> ``q4_lite``; None for ``qwen4exp`` and every other family."""
    if not isinstance(family, str) or not family.startswith(FAMILY_PREFIX):
        return None
    shape = family[len(FAMILY_PREFIX):]
    return shape if valid(shape) else None


def reference(shape: str) -> str:
    """The run config's ``exe`` for a model of this shape: ``component:strata-q4-lite``."""
    return ec.REFERENCE_PREFIX + component_id(shape)


def exe_name() -> str:
    return "strata.exe" if os.name == "nt" else "strata"


# ---------------------------------------------------------------------------------------------- where, what is installed

def shapes_dir(components: Path | None = None) -> Path:
    return (Path(components) if components else ec.components_dir()) / DIR


def root(shape: str, components: Path | None = None) -> Path:
    """The component folder for this model shape."""
    if not valid(shape):
        raise ValueError(f"{shape!r} is not a model shape name")
    return shapes_dir(components) / shape


def installed(shape: str, components: Path | None = None) -> list[ec.EngineComponent]:
    """The engine packages of `shape` that can be read (nothing is hashed), oldest first."""
    found, _ = ec.scan(root(shape, components), component_id(shape))
    return sorted(found, key=lambda item: (ec._version_key(item.version), item.root.name))


def installed_shapes(components: Path | None = None) -> list[str]:
    """The shapes that have at least one readable engine package here."""
    try:
        names = sorted(d.name for d in shapes_dir(components).iterdir() if d.is_dir() and valid(d.name))
    except OSError:
        return []
    return [name for name in names if installed(name, components)]


def newest_version(shape: str, components: Path | None = None) -> str | None:
    found = installed(shape, components)
    return found[-1].version if found else None


def find(shape: str, components: Path | None = None, *, backend: str | None = None, full: bool = False, title: str | None = None) -> ec.EngineComponent:
    """The engine of `shape` for this PC (`ShapeEngineMissing` / `EngineIntegrityError` when there is none that can start)."""
    try:
        return ec.resolve(root(shape, components), backend=backend, full=full, component_id=component_id(shape))
    except ec.EngineIntegrityError:
        raise
    except ec.EngineMissing as exc:
        raise ShapeEngineMissing(shape, exc.reason, root(shape, components), problems=exc.problems, title=title) from None


class ShapeEngineMissing(ec.EngineMissing):
    """No compatible local engine for this model shape."""

    code = "shape_engine_missing"

    def __init__(self, shape: str, reason: str, where: Path | None = None, *, problems: list | None = None, title: str | None = None):
        self.shape = shape
        self.reason = reason
        self.root = where
        self.problems = problems or []
        self.plain_notice = None
        model = shown(shape, title)
        location = f" under {where}" if where else ""
        RuntimeError.__init__(
            self, f"No compatible engine for {model}{location}: {reason}. "
            f"Provide a local package built for the {shape} geometry."
        )
        self.what = f"the engine for {model}"
        self.command = None


def status(components: Path | None = None) -> list[dict]:
    """Report packages and compatibility for each installed model shape."""
    rows = []
    for shape in installed_shapes(components):
        row = {"shape": shape, "component": component_id(shape), "installed": [item.to_dict() for item in installed(shape, components)], "usable": False, "engine": None}
        try:
            chosen = find(shape, components)
            row["engine"], row["usable"] = chosen.to_dict(), True
        except ec.EngineMissing as exc:
            row["notice"] = str(exc)
        rows.append(row)
    return rows


def check_geometry(exe: Path, shape: str, env: dict | None = None, timeout: float = 60.0) -> tuple[bool, str]:
    """Check that --geometry reports the shape named in the local manifest."""
    import subprocess
    try:
        done = subprocess.run([str(exe), "--geometry"], capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(Path(exe).parent), env=env)
    except (OSError, subprocess.SubprocessError):
        return False, NO_SHAPE_ANSWER
    named = ((done.stdout or "").strip().splitlines() or [""])[0].strip()
    if done.returncode != 0 or not named or named.startswith("strata") or " " in named:
        return False, NO_SHAPE_ANSWER                     # an engine that does not know the flag (or answers something else)
    if named != shape:
        return False, f"it was built for a different model shape ({named})"
    return True, ""
