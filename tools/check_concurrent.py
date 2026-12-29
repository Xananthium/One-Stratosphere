#!/usr/bin/env python3
"""Run Strata's bounded queue models and replay the C++ controllers. Requires PDD Kit and C++20."""

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADERS = ROOT / "engine/include/strata"


def check(model, out):
    for cfg in sorted(model.glob("*.cfg")):
        run = subprocess.run(["pdd-kit", "tool", "tla", "tlc", str(cfg.with_suffix(".tla")), "-workers", "1"],
                             cwd=ROOT, text=True, stdout=subprocess.PIPE)
        if run.returncode or not run.stdout.startswith("PASS:"):
            raise SystemExit(run.stdout or f"TLC failed for {cfg}")
        print(cfg.stem, run.stdout.splitlines()[0], flush=True)
    report = out / (model.stem + ".json")
    subprocess.run(["pdd-kit", "tool", "tla", "differential", str(model / "crosscheck"),
                    "--seed", "42", "--out", str(report)], cwd=ROOT, check=True)
    data = json.loads(report.read_text())
    if data["errors"] or data["disagreements"] or data["cases"] != 100 or not data["edge_cases"]:
        raise SystemExit(f"Replay failed for {model.stem}: {data}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for unit in ("program/PrefillStep.model", "prefill/RoutedStream.model"):
            check(HEADERS / unit, Path(tmp))
