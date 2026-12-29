#!/usr/bin/env python3
"""Small load generator for the OpenAI-compatible server: C clients at once, each a different prompt.

    python3 terminal/tools/serve_load.py http://127.0.0.1:8080 --clients 1,2,4,8 --rounds 3 --max-tokens 256
    python3 terminal/tools/serve_load.py http://127.0.0.1:8080 --workload short
    python3 terminal/tools/serve_load.py http://127.0.0.1:8080 --workload history

The default essay workload reports median burst throughput. Use --save DIR and
--compare DIR with the same --nonce to compare greedy answers. The README's
short benchmark needs an idle One Stratosphere server with at least eight slots. It
pools tokens and wall time over three bursts per width after a warm-up.
History loads eight uncached 98K prompts from the bundled fixture, then
measures follow-ups. Use an idle server with a fresh cache.

All use streamed completion usage. A text update can contain several tokens.
Per-request rates cover the first to last text update, excluding the first token.
Invalid bursts stop the run before a summary or JSON report is written.
"""
import argparse, gzip, json, os, statistics, sys, threading, time, urllib.request
from pathlib import Path

TOPICS = [
    "the history of lighthouses and how their lenses worked",
    "how a mechanical watch keeps time",
    "why bridges are built as arches and as suspension spans",
    "the water cycle and what a drought does to a river valley",
    "how bread rises, from yeast to crust",
    "the design of a medieval castle and why walls were stepped",
    "how a transistor switches, explained for a curious teenager",
    "the life of a honey bee colony through one year",
]


WORKSHOP = [
    "Write a tutorial with a complete Python implementation of streaming quantiles for temperature "
    "sensors. Give numerical examples, explain merge order, discuss memory use, and include unit tests.",
    "Design a migration plan for a city library merging three independently run catalogs. Describe "
    "record formats, remapping IDs, conflicting book editions, and how to keep lending operational until "
    "cutover.",
    "Write a Rust implementation of a bounded circular queue with iterators. Explain how its state "
    "changes, show worked examples, and include a full test suite with boundary cases.",
    "Write a naturalistic travel diary about a week of train rides through an imaginary coastal region. "
    "Include lively dialogue, detailed landscapes, ordinary delays and recurring people.",
    "Design a PostgreSQL schema and realistic seed dataset for a community garden. Include grants, "
    "planting dates, seed exchanges and monthly attendance, and write analytical queries and indexes.",
    "Explain how a distributed build system can schedule competing compilers on heterogeneous machines. "
    "Include worked timing tables, three scheduling strategies, and specific observability "
    "recommendations.",
    "Develop a complete Typescript client for an offline first note editor. Discuss local persistence, "
    "conflict resolution and merging edits from a second device. Include a runnable example.",
    "Draft a guide for a museum digitizing letters, field sketches and photographs. Show metadata "
    "records for multiple eras, provenance rules and a complete workflow for conservators.",
]


def history_prefixes():
    with gzip.open(Path(__file__).parent / "fixtures" / "history.json.gz", "rt", encoding="utf-8") as source:
        excerpts = json.load(source)
    if not isinstance(excerpts, list) or len(excerpts) != 8 or not all(isinstance(t, str) and t for t in excerpts):
        raise ValueError("expected eight history excerpts")
    return [f"Reference log S104-3 item {i:02d}. Acknowledge the following reference by saying Ready.\n\n" +
            "".join(excerpts[(i + j) % 8] for j in range(3)) + "\n\nEnd of offline reference. Say Ready."
            for i in range(8)]


def prompt_for(i: int, words: int, nonce: str = "") -> str:
    topic = TOPICS[i % len(TOPICS)]
    return (f"[request {i}{nonce}] Write a clear, well organised essay of about {words} words on {topic}. "
            f"Use plain prose, no lists.")


def request(url, key, path, body=None):
    headers = {"Authorization": "Bearer " + key} if key else {}
    if body is not None:
        headers.update({"Content-Type": "application/json", "Accept": "text/event-stream"})
    return urllib.request.Request(url.rstrip("/") + path, headers=headers,
                                  data=json.dumps(body).encode() if body is not None else None)


def read_stream(response, sent):
    text, gaps = [], []
    finish = usage = first = last = None
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError("server returned a stream error")
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
            if piece:
                now = time.perf_counter()
                if last is None:
                    first = now
                else:
                    gaps.append(1000 * (now - last))
                last = now
                text.append(piece)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
        if event.get("usage") is not None:
            usage = event["usage"]
    else:
        raise ValueError("stream ended before [DONE]")
    if first is None or finish not in ("length", "stop"):
        raise ValueError("empty or unfinished response")
    tokens = (usage or {}).get("completion_tokens")
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("missing or invalid usage.completion_tokens")
    return {"first": first - sent, "tokens": tokens, "duration": last - first, "gaps": gaps,
            "text": "".join(text), "err": None, "usage": usage, "first_at": first}


def one(url, key, model, i, words, max_tokens, res, extra, think, nonce="", *, rep=None, gate=None, stagger=0,
        history=None, width=1):
    # strata_bench also calls this function for its essay bursts.
    if rep is None:
        prompt = prompt_for(i, words, nonce)
        options = {"temperature": 0}
        if not think:
            options["reasoning_effort"] = "none"
    else:
        topic = WORKSHOP[(i + rep) % len(WORKSHOP)]
        prompt = (f"Workshop {rep * 17 + i + 1}. {topic} Write at least 1,600 words for a technically literate reader. "
                  "Be concrete, vary the examples, and give a complete explanation.")
        options = {"strata_checkpoint": history is not None, "seed": 897623 + rep * 100 + i}
    messages = [{"role": "user", "content": history if history is not None else prompt}]
    if history is not None and max_tokens > 1:
        messages += [{"role": "assistant", "content": "Ready."}, {"role": "user", "content": f"{width} {prompt}"}]
    body = {"model": model, "messages": messages, "stream": True, **options, "max_tokens": max_tokens}
    if not think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    body.update(extra)
    body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
    sent = time.perf_counter()
    try:
        req = request(url, key, "/v1/chat/completions", body)
        if gate is not None:
            gate.wait()
        if stagger and i:
            time.sleep(stagger * i)
        sent = time.perf_counter()
        with urllib.request.urlopen(req, timeout=900) as response:
            result = read_stream(response, sent)
    except Exception as e:                          # noqa: BLE001
        result = {"first": None, "tokens": 0, "text": "", "err": repr(e)}
    end = time.perf_counter()
    res[i] = dict(result, total=end - sent, end=end)


def pct(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def get(a, path):
    with urllib.request.urlopen(request(a.url, a.key, path), timeout=6) as response:
        return json.load(response)


def idle_totals(a, clients):
    metrics = get(a, "/metrics")
    live = metrics["live"]
    idle = sum(s["state"] == "idle" for s in live.get("slots", []))
    if idle < clients or live["running"] or live["waiting"] or live.get("queued"):
        raise ValueError(f"{a.workload} benchmark needs an idle One Stratosphere server with at least {clients} slots")
    return metrics["engine"]["gen"], metrics["totals"]


def history_usage(usage, cold):
    prompt = usage["prompt_tokens"]
    reused = usage["prompt_tokens_details"]["cached_tokens"]
    if type(prompt) is not int or type(reused) is not int or not 0 <= reused <= prompt:
        raise ValueError("invalid prompt or cached token count")
    fresh = prompt - reused
    if cold and (reused or fresh <= 97000):
        raise ValueError("history needs eight uncached 98K prompts")
    if not cold and (reused <= 97000 or fresh >= 160):
        raise ValueError(f"history cache miss ({reused} reused and {fresh} fresh tokens)")
    return fresh, reused


def prompt_totals(results):
    return {key: sum(r[key] for r in results) for key in ("fresh_tokens", "reused_tokens")}


def burst(a, c, rd, limit):
    fixed = a.workload != "essay"
    history = a.workload == "history"
    if fixed:
        generation, before = idle_totals(a, c)
    res = {}
    gate = threading.Barrier(c + 1, timeout=10)
    nonce = f" {a.nonce}-{c}-{rd}" if a.nonce else ""
    threads = [threading.Thread(target=one, args=(a.url, a.key, a.model, i, a.words, limit, res, {}, a.think, nonce),
                                kwargs=dict(gate=gate, stagger=a.stagger, rep=rd if fixed else None,
                                            history=a.prefixes[i] if history else None, width=c))
               for i in range(c)]
    for t in threads:
        t.start()
    start = time.perf_counter()
    try:
        gate.wait()
    finally:
        for t in threads:
            t.join()
    results = [res[i] for i in range(c)]
    for i, r in enumerate(results):
        if r["err"]:
            raise ValueError(f"request {i} failed: {r['err']}")
        if fixed and r["tokens"] != limit:
            raise ValueError(f"request {i} produced {r['tokens']} of {limit} tokens")
        if history:
            r["fresh_tokens"], r["reused_tokens"] = history_usage(r["usage"], limit == 1)
            r["first_from_start"] = r["first_at"] - start
    wall = max(r["end"] for r in results) - start
    tokens = sum(r["tokens"] for r in results)
    if fixed:
        # Other requests are either still live or counted in the totals.
        current, after = idle_totals(a, c)
        if current != generation or before["since"] != after["since"]:
            raise ValueError("server restarted during the burst")
        if after["requests"] - before["requests"] != c or after["output_tokens"] - before["output_tokens"] != tokens:
            raise ValueError("mixed traffic or inconsistent server totals")
        if (not history or limit == 1) and after["reused"] != before["reused"]:
            raise ValueError("prompt prefix reused during the burst")
    return wall, tokens, results


def summarize(c, rows, short):
    rates = [tokens / wall for wall, tokens, _ in rows]
    tokens = sum(n for _, n, _ in rows)
    pooled = tokens / sum(wall for wall, _, _ in rows)
    requests = [r for _, _, batch in rows for r in batch]
    firsts = [r["first"] for r in requests]
    latencies = [r["total"] for r in requests]
    per = [(r["tokens"] - 1) / r["duration"] for r in requests if r["duration"] > 0 and r["tokens"] > 1]
    gaps = [g for r in requests for g in r["gaps"]]
    return {"clients": c, "total_tps": pooled if short else statistics.median(rates),
            "pooled_tps": pooled, "round_tps": rates, "tokens": tokens,
            "per_req_tps": statistics.median(per) if per else None,
            "first_p50": pct(firsts, .5), "first_p95": pct(firsts, .95),
            "lat_p50": pct(latencies, .5), "lat_p95": pct(latencies, .95),
            "p95_gap_ms": pct(gaps, .95) if gaps else None, "errors": 0,
            **(prompt_totals(requests) if "fresh_tokens" in requests[0] else {})}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--workload", choices=("essay", "short", "history"), default="essay",
                    help="short and history run fixed benchmarks against an idle One Stratosphere server")
    ap.add_argument("--clients", help="essay client counts (default 1,2,4,8)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, help="essay output limit (default 256)")
    ap.add_argument("--words", type=int, default=800, help="requested essay length")
    ap.add_argument("--model", help="defaults to strata for essays and the server model otherwise")
    ap.add_argument("--key", default=os.environ.get("STRATA_KEY", ""))
    ap.add_argument("--nonce", default=str(int(time.time())),
                    help="essay prefix for fresh prompts. Fix it to compare runs or use '' for repeats")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--stagger", type=float, default=0.0, help="seconds between the starts of the clients of a burst")
    ap.add_argument("--save", type=Path, help="write every answer (clients/round/request) here")
    ap.add_argument("--compare", type=Path, help="compare every answer with the files a --save run wrote")
    ap.add_argument("--json", help="write the table as JSON")
    a = ap.parse_args(argv)
    if a.save and a.compare and a.save.resolve() == a.compare.resolve():
        ap.error("save and compare need different directories")
    fixed = a.workload != "essay"
    history = a.workload == "history"
    if fixed:
        if (a.clients not in (None, "1,4,8") or a.rounds != 3 or a.max_tokens not in (None, 512)
                or a.think or a.stagger):
            ap.error(f"{a.workload} uses 1,4,8 clients, 3 rounds, 512 tokens, no thinking or stagger")
        if history:
            try:
                a.prefixes = history_prefixes()
            except (OSError, ValueError, EOFError) as e:
                ap.error(f"cannot load history fixture: {e}")
        clients = [1, 4, 8]
        schedule = [(8, 0, 1)] if history else [(8, 4, 128)]
        middle = [8, 4, 1] if history else [4, 8, 1]
        for rd, widths in enumerate((clients, middle, [8, 1, 4])):
            schedule.extend((c, rd, 512) for c in widths)
    else:
        try:
            clients = [int(x) for x in (a.clients or "1,2,4,8").split(",")]
        except ValueError:
            ap.error("clients must be comma-separated integers")
        if min(clients) < 1 or a.rounds < 1 or a.stagger < 0 or (a.max_tokens is not None and a.max_tokens < 1):
            ap.error("clients, rounds and token limits must be positive, stagger must be nonnegative")
        schedule = [(c, rd, a.max_tokens or 256) for c in clients for rd in range(a.rounds)]
    rows = {c: [] for c in clients}
    bad = 0
    for index, (c, rd, limit) in enumerate(schedule):
        warmup = fixed and index == 0
        label = ("cold" if history else "warm-up") if warmup else f"c={c} round={rd}"
        try:
            if not a.model:
                a.model = get(a, "/v1/models")["data"][0]["id"] if fixed else "strata"
            wall, tokens, results = burst(a, c, rd, limit)
        except (OSError, ValueError, KeyError, IndexError, TypeError, threading.BrokenBarrierError) as e:
            print(f"{label} rejected: {str(e) or type(e).__name__}", file=sys.stderr)
            return 1
        print(f"{label}: {tokens} tokens in {wall:.3f}s = {tokens / wall:.2f} tok/s total", flush=True)
        if history:
            counts = prompt_totals(results)
            print(f"  prompt tokens: {counts['fresh_tokens']} fresh, {counts['reused_tokens']} reused", flush=True)
            if warmup:
                # First and last arrivals use the burst clock. Median uses individual send times.
                times = [r["first_from_start"] for r in results]
                median = statistics.median(r["first"] for r in results)
                cold = dict(counts, first_s=min(times), median_s=median, last_s=max(times))
                print(f"  cold first/median/last (s): {min(times):.3f}/{median:.3f}/{max(times):.3f}", flush=True)
        if warmup:
            continue
        for i, r in enumerate(results):
            path = Path(f"c{c}", f"r{rd}", f"{i}.txt")
            text = r.pop("text")
            if a.save:
                dest = a.save / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text, encoding="utf-8")
            if a.compare:
                if not (a.compare / path).is_file():
                    print(f"  MISSING {path}")
                    bad += 1
                    continue
                ref = (a.compare / path).read_text(encoding="utf-8")
                if ref != text:
                    n = next((k for k, (x, y) in enumerate(zip(ref, text)) if x != y), min(len(ref), len(text)))
                    print(f"  DIFF c={c} round={rd} req={i}: first difference at char {n}")
                    bad += 1
        rows[c].append((wall, tokens, results))

    out = [summarize(c, rows[c], fixed) for c in clients]
    print("\nclients  total tok/s  per-req tok/s  first p50/p95 (s)  latency p50/p95 (s)  p95 gap (ms)")
    for s in out:
        per = "-" if s["per_req_tps"] is None else f"{s['per_req_tps']:.2f}"
        gap = "-" if s["p95_gap_ms"] is None else f"{s['p95_gap_ms']:.1f}"
        print(f"{s['clients']:>7}  {s['total_tps']:>11.2f}  {per:>13}  "
              f"{s['first_p50']:>7.3f}/{s['first_p95']:<7.3f}  {s['lat_p50']:>8.2f}/{s['lat_p95']:<8.2f}  {gap:>10}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as stream:
            json.dump({"cold": cold, "followups": out} if history else out, stream, indent=1, allow_nan=False)
    if a.compare:
        print("compare:", "ALL IDENTICAL" if not bad else f"{bad} DIFFERENT")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
