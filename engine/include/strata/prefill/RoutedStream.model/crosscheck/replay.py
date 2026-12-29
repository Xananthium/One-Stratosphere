"""Replay the instrumented C++ walk in one TLC search with one initial state per case."""
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile

# kind (0 unused, 1 routed, 2 staged), ring, depth, reveal tick, stop after N copies, batch width
edges = [
    ("1001", 1, 2, 0, 0, 1),  # refill after two dropped wraps
    ("2000", 6, 1, 0, 0, 2),  # dropped suffix and a whole dropped batch
    ("1101", 6, 2, 0, 0, 2),  # two physical slots share one consumer event
    ("1111", 6, 2, -1, 0, 2),  # two full fused groups
    ("0000", 2, 2, 0, 0, 1),  # skip beyond the ring without taking a slot
    ("0000", 2, 1, -1, 0, 1),  # never published
    ("1111", 2, 2, 0, 0, 1),  # wrap with both slots busy
    ("1002", 2, 1, 2, 0, 1),  # routing arrives during throttle
    ("1111", 2, 2, -1, 1, 1),  # stop after submission before publication
]
count = int(os.environ.get("PDD_CASES", 100))
rng = random.Random(os.environ.get("PDD_SEED", "42"))
cases = edges.copy()
for _ in range(count):
    ring = rng.choice((1, 2, 6))
    cases.append(("".join(rng.choices("012", k=4)), ring, rng.randint(1, 2), rng.randint(-1, 6),
                  rng.choice((0, 0, 0, 1, 2, 3)), rng.randint(1, max(1, ring // 3))))

with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra",
                    "trace.cpp", "-o", work / "trace"], check=True)
    rows = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    traces = subprocess.check_output([work / "trace"], input=rows, text=True).splitlines()
    if len(traces) != len(cases):
        raise RuntimeError("incomplete trace recording")
    for path in ("../RoutedStream.tla", "Replay.tla", "Replay.cfg"):
        shutil.copy(path, work)
    (work / "Traces.tla").write_text("---- MODULE Traces ----\ntraces == <<\n" +
                                     ",\n".join(traces) + "\n>>\n====\n")
    run = subprocess.run(["pdd-kit", "tool", "tla", "tlc", "Replay.tla", "-workers", "1"],
                         cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if run.returncode:
        raise RuntimeError(run.stdout)
    accepted = set(map(int, re.findall(r'<<"accepted",\s*(\d+)>>', run.stdout)))

missing = []
for index, case in enumerate(cases, 1):
    ok = index in accepted
    print(index, "accepted" if ok else "unmatched", case)
    if not ok:
        missing.append(dict(index=index, case=case))
print(json.dumps(dict(cases=count, edge_cases=len(edges), disagreements=len(missing),
                      replayed=len(cases), examples=missing[:5])))
