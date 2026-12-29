"""Offline checks for the streaming load client."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import serve_load as load


def stream(tokens=8, **usage):
    return [b": keep-alive\n", b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n',
            b'data: {"choices":[{"delta":{"reasoning":"first"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"second"}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n',
            b'data: ' + json.dumps({"choices": [], "usage": {"completion_tokens": tokens, **usage}}).encode() + b'\n',
            b'data: [DONE]\n']


class LoadTest(unittest.TestCase):
    def test_usage_and_timing(self):
        with patch.object(load.time, "perf_counter", side_effect=[11, 11.5]):
            result = load.read_stream(stream(), 10)
        self.assertEqual((result["first"], result["text"], result["tokens"]), (1, "firstsecond", 8))
        result["total"] = 4  # Includes a slow finish and usage trailer.
        rows = [(wall, 8, [result]) for wall in (4, 5, 15)]
        short = load.summarize(1, rows, True)
        self.assertEqual(short["total_tps"], 1)
        self.assertEqual(short["per_req_tps"], 14)
        self.assertEqual(short["p95_gap_ms"], 500)
        self.assertEqual(load.summarize(1, rows, False)["total_tps"], 8 / 5)

    def test_bad_streams(self):
        data = stream()
        for bad in [data[:-1], data[:-2] + data[-1:], data[:4] + data[5:], data[4:],
                    [b'data: {"error":{}}'] + data, [b'data: {'] + data,
                    *(stream(n) for n in (0, -1, True, None, "2", 2.5))]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load.read_stream(bad, 0)

    def test_legacy_client(self):
        response = b'data: {"choices":[{"delta":{"content":"X"},"finish_reason":"stop"}],'
        response += b'"usage":{"completion_tokens":1}}\ndata: [DONE]\n'
        with patch.object(load.urllib.request, "urlopen", return_value=io.BytesIO(response)) as mock:
            results = {}
            load.one("http://example.invalid", "", "model", 0, 80, 1, results, {}, False, " nonce")
        body = json.loads(mock.call_args.args[0].data)
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["messages"][0]["content"], load.prompt_for(0, 80, " nonce"))
        self.assertTrue(body["stream_options"]["include_usage"])
        self.assertIsNone(load.summarize(1, [(1, 1, [results[0]])], False)["per_req_tps"])

    def test_essay_save_compare_and_failure(self):
        args = ["http://example.invalid", "--clients", "1", "--rounds", "1", "--nonce", "repeat"]
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            with patch.object(load.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"".join(stream()))):
                self.assertEqual(load.main(args + ["--save", folder]), 0)
                saved = Path(folder, "c1", "r0", "0.txt")
                self.assertEqual(saved.read_text(), "firstsecond")
                self.assertEqual(load.main(args + ["--compare", folder]), 0)
                saved.write_text("changed")
                self.assertEqual(load.main(args + ["--compare", folder]), 1)
                saved.unlink()
                self.assertEqual(load.main(args + ["--compare", folder]), 1)
            with patch.object(load.urllib.request, "urlopen", return_value=io.BytesIO(b"data: [DONE]\n")):
                with contextlib.redirect_stderr(io.StringIO()) as errors:
                    self.assertEqual(load.main(args), 1)
                    self.assertIn("request 0 failed", errors.getvalue())

    def run_fixed(self, change=None, workload="short"):
        sent, widths = [], []
        history = workload == "history"

        def respond(req, timeout):
            self.assertEqual(req.get_header("Authorization"), "Bearer test")
            if req.selector == "/v1/models":
                return io.BytesIO(b'{"data":[{"id":"demo"}]}')
            if req.selector == "/metrics":
                totals = dict(requests=len(sent), output_tokens=sum(r["max_tokens"] for r in sent), reused=0, since=1)
                if history:
                    totals["reused"] = 98000 * len(sent[8:])
                if sent and change:
                    totals.update(change)
                widths.append(len(sent))
                live = dict(running=0, waiting=0, slots=[{"state": "idle"}] * 8)
                return io.BytesIO(json.dumps(dict(engine={"gen": 1}, live=live, totals=totals)).encode())
            self.assertEqual(req.selector, "/v1/chat/completions")
            body = json.loads(req.data)
            sent.append(body)
            if history:
                cached = 0 if body["max_tokens"] == 1 else 98000
                return io.BytesIO(b"".join(stream(body["max_tokens"], prompt_tokens=98080,
                                                  prompt_tokens_details={"cached_tokens": cached})))
            return io.BytesIO(b"".join(stream(body["max_tokens"])))

        with tempfile.TemporaryDirectory() as folder, patch.object(load.urllib.request, "urlopen", respond):
            path = Path(folder, "out.json")
            output, errors = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                rc = load.main(["http://example.invalid", "--key", "test", "--workload", workload, "--json", str(path)])
            if change:
                self.assertEqual(rc, 1)
                self.assertIn("rejected", errors.getvalue())
                self.assertFalse(path.exists())
                return
            self.assertEqual(rc, 0, errors.getvalue())
            report = json.loads(path.read_text())
            if history:
                self.assertIn("cold first/median/last", output.getvalue())
                cold, report = report["cold"], report["followups"]
                self.assertEqual((cold["fresh_tokens"], cold["reused_tokens"]), (8 * 98080, 0))
                self.assertLessEqual(cold["first_s"], cold["last_s"])
                for row in report:
                    self.assertEqual(row["fresh_tokens"], 80 * 3 * row["clients"])
                    self.assertEqual(row["reused_tokens"], 98000 * 3 * row["clients"])
            self.assertEqual([s["tokens"] for s in report], [1536, 6144, 12288])
        order = [8, 1, 4, 8, 8, 4, 1, 8, 1, 4] if history else [8, 1, 4, 8, 4, 8, 1, 8, 1, 4]
        self.assertEqual([end - start for start, end in zip(widths[::2], widths[1::2])], order)
        self.assertTrue(all(b["max_tokens"] == (1 if history else 128) for b in sent[:8]))
        for b, width in zip(sent, (n for n in order for _ in range(n))):
            self.assertEqual(b["model"], "demo")
            self.assertEqual(b["strata_checkpoint"], history)
            self.assertFalse(b["chat_template_kwargs"]["enable_thinking"])
            self.assertTrue(b["stream_options"]["include_usage"])
            self.assertNotIn("temperature", b)
            self.assertNotIn("reasoning_effort", b)
            rd, i = divmod(b["seed"] - 897623, 100)
            prefix = f"Workshop {17 * rd + i + 1}. {load.WORKSHOP[(rd + i) % 8]}"
            if history:
                self.assertTrue(b["messages"][0]["content"].startswith(f"Reference log S104-3 item {i:02d}."))
                if b["max_tokens"] == 1:
                    self.assertEqual((rd, len(b["messages"])), (0, 1))
                    continue
                self.assertEqual(b["messages"][1], {"role": "assistant", "content": "Ready."})
                prefix = f"{width} {prefix}"
            self.assertTrue(b["messages"][-1]["content"].startswith(prefix))

    def test_workload(self):
        self.run_fixed()
        self.run_fixed(workload="history")

    def test_history_fixture(self):
        # Includes every excerpt, the rotation order, markers and whitespace.
        digest = hashlib.sha256("".join(load.history_prefixes()).encode()).hexdigest()
        self.assertEqual(digest, "cbff9f4f6e26f12530721a966fa8f99327156226cd40d478787fa0118ce54748")

    def test_history_cache_validation(self):
        for cold, prompt, cached in [(True, 98000, 1), (True, 97000, 0), (False, 97001, 97000),
                                     (False, 98160, 98000), (False, 98000, 98001), (False, 98000, None)]:
            usage = {"prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached}}
            with self.subTest(usage=usage), self.assertRaises(ValueError):
                load.history_usage(usage, cold)

    def test_mixed_and_reused(self):
        self.run_fixed({"requests": 9})
        self.run_fixed({"reused": 1})
        self.run_fixed({"since": 2})


if __name__ == "__main__":
    unittest.main()
