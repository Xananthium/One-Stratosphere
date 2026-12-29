"""Compile the real queue planner and replay each decision sequence in TLC."""
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import tempfile

rng = random.Random(os.environ.get("PDD_SEED", "42"))
count = int(os.environ.get("PDD_CASES", 100))
# Uncached tokens, step budget, decode rows, stages, scratch rows, interrupt after, fail on (-1 drain).
edges = [
    ([98073] * 8, 33024, 0, 3, 11008, 0, 0),
    ([98073] * 8, 33024, 24, 3, 5504, 2, 0),
    ([90000, 90000], 32768, 16, 3, 11008, 1, 0),
    ([32757], 3 * 11008, 28, 3, 11008, 0, 0),
    ([8192] * 8, 3 * 11008, 0, 3, 11008, 0, 0),
    ([8192] * 7, 3 * 11008, 4, 3, 11008, 1, 0),
    ([8192, 8192, 8000, 8192], 16384, 0, 3, 11008, 0, -1),
    ([90866, 90714], 32768, 16, 3, 11008, 0, 0),
    ([90000, 36, 90000], 32768, 4, 3, 11008, 0, 0),
    ([24576], 32768, 0, 3, 11008, 1, 0),
    ([24576], 32768, 0, 3, 11008, 0, 2),
    ([24576], 32768, 0, 3, 11008, 0, -1),
    ([0, 123], 16, 16, 1, 256, 0, 0),
    ([0, 1, 2], 8192, 1, 3, 8192, 0, 0),
    ([40000] * 16, 32768, 0, 3, 11008, 2, 0),
]
cases = edges.copy()
for _ in range(count):
    n = rng.randint(1, 16)
    q = [rng.randint(0, 262144) for _ in range(n)]
    stages = rng.randint(1, 4)
    room = rng.choice([256, 2048, 4096, 8192, 11008])
    cases.append((q, min(room * stages, 32768), rng.randint(0, 16), stages, room,
                  rng.choice([0, 0, 1, 2]), rng.choice([0, 0, 0, 1, 2, -1])))

# Fixed offsets are relative to the reused prefix, as in the model.
checkpoint_cases = [
    ([4448], 32768, 0, 3, 11008, 1, 0, [[4444]]),
    ([4448], 32768, 0, 3, 4096, 0, 2, [[4444]]),
    ([90000], 32768, 16, 3, 11008, 0, 0, [[13150]]),
    ([90000, 90000], 32768, 16, 3, 11008, 0, 0, [[16372], [32768]]),
    ([90000, 90000], 32768, 16, 3, 11008, 1, -1, [[16372], [16372]]),
]

def seq(values):
    return "<<" + ",".join(map(str, values)) + ">>"

rows, data = [], []
for i, (q, b, d, s, c, stop, fail, *fixed) in enumerate(cases + checkpoint_cases):
    fields = [len(q), b, d, s, c, stop, fail]
    cuts = []
    for slot, n in enumerate(q):
        if fixed:
            marks = fixed[0][slot]
        else:
            marks = sorted({rng.randint(1, min(32768, n)) for _ in range(3)}) if n and i >= len(edges) else []
        fields.extend([n, rng.randint(0, 90000), len(marks), *marks])
        cuts.append("{" + ",".join(map(str, marks)) + "}")
    rows.append(" ".join(map(str, fields)) + "\n")
    data.append(f"[input |-> [q |-> {seq(q)}, budget |-> {b}, decode |-> {d}, stages |-> {s}, "
                f"room |-> {c}, cuts |-> {seq(cuts)}], stop |-> {stop}, fail |-> {fail}, seen |-> ")

# Initial pieces, offers (0 keep, 1/2 repack, f finish next, s stop, x throw), busy polls,
# failed launch index (zero means none), final downstream failure.
rolling = [
    (3, "0", 0, 0, 0),
    (3, "f", 0, 0, 0),    # Preserve the second piece, release the third.
    (4, "g", 0, 0, 0),    # Preserve two handoffs and release the fourth.
    (4, "g1", 0, 0, 0),   # Shorter arrival on the very next handoff.
    (3, "f1", 0, 0, 0),   # A short arrival can still follow it.
    (3, "f", 0, 2, 0),    # Retained piece fails to launch.
    (3, "f", 0, 0, 1),    # Downstream failure after shortening.
    (3, "1", 0, 0, 0),    # Replace [2,3] with [4] while 1 is in flight.
    (3, "22", 0, 0, 0),   # Replace twice, preserving 1 then [1,4].
    (3, "i", 0, 0, 0),    # Slot 4 goes before 2 and 3 while 1 is in flight.
    (3, "ji", 0, 0, 0),   # Urgent groups must leave the original reader a turn.
    (3, "aj", 0, 0, 0),   # Append behind a leader and then interrupt.
    (3, "ij1", 0, 0, 0),  # Replace only the unissued suffix after two insertions.
    (3, "is", 0, 0, 0),   # Stop after the short piece.
    (1, "0i", 1, 0, 0),   # A late insertion during the final poll.
    (3, "ji", 0, 4, 0),   # A launch fails while the older suffix is queued.
    (3, "i", 0, 0, 1),    # Late worker failure after resuming the long read.
    (1, "01", 1, 0, 0),   # An arrival after polling the last handoff.
    (1, "00101", 3, 0, 0),
    (1, "0", 3, 0, 0),    # Repeated offer of the same prefix.
    (3, "s", 0, 0, 0),    # Stop with an unissued suffix.
    (1, "0s", 1, 0, 0),   # Stop during the tail.
    (1, "0x", 1, 0, 0),   # Scheduler throws while a worker owns a piece.
    (3, "2x", 0, 0, 0),
    (1, "0", 0, 1, 0),
    (1, "01", 1, 2, 0),   # Failure launching the late arrival.
    (3, "2", 1, 0, 1),    # Downstream failure after replan and timeout.
    (3, "s", 0, 0, 1),    # Failed blocking drain publishes nothing.
]


def replay(source, model, module, inputs, prefixes=None):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-pthread", "-I../../../..",
                        source, "-o", work / "trace"], check=True)
        traces = subprocess.check_output([work / "trace"], input="".join(inputs), text=True).splitlines()
        if len(traces) != len(inputs):
            raise RuntimeError(f"missing C++ trace in {source}")
        if prefixes is not None:
            traces = [p + t + "]" for p, t in zip(prefixes, traces)]
        for path in (f"../{model}.tla", f"../{model}Spec.tla", f"{module}.tla", f"{module}.cfg"):
            shutil.copy(path, work)
        (work / "Traces.tla").write_text("---- MODULE Traces ----\nEXTENDS Integers\ntraces == <<\n" +
                                         ",\n".join(traces) + "\n>>\n====\n")
        run = subprocess.run(["pdd-kit", "tool", "tla", "tlc", f"{module}.tla", "-workers", "1"],
                             cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if run.returncode or not run.stdout.startswith("PASS:"):
            raise RuntimeError(run.stdout)
        accepted = set(map(int, re.findall(r'<<"accepted",\s*(\d+)>>', run.stdout)))
        return [f"{model}/{i}" for i in range(1, len(inputs)+1) if i not in accepted]


missing = replay("trace.cpp", "PrefillStep", "Replay", rows, data)
scripts = [" ".join(map(str, case)) + "\n" for case in rolling]
missing += replay("rolling.cpp", "Rolling", "RollingReplay", scripts)
print(json.dumps(dict(cases=count, edge_cases=len(edges)+len(checkpoint_cases)+len(rolling), disagreements=len(missing),
                      replayed=len(rows)+len(rolling), examples=missing[:5])))
