"""Per-user state for One Stratosphere."""

from __future__ import annotations

import os
from pathlib import Path


def state_base(environ=None, *, windows: bool | None = None, home: Path | None = None) -> Path:
    """Return the root directory for process state and draft measurements."""
    environ = os.environ if environ is None else environ
    windows = os.name == "nt" if windows is None else windows
    home = Path.home() if home is None else home
    if windows:
        local = environ.get("LOCALAPPDATA") or str(home / "AppData" / "Local")
        return Path(local) / "One Stratosphere"
    return Path(environ.get("XDG_STATE_HOME") or str(home / ".local" / "state")) / "one-stratosphere"
