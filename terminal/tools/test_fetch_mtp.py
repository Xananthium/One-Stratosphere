"""Offline checks for the pinned draft layer and strict range downloads."""
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_mtp as fetch
import prepare_qwen as prep


def response(data, span, status=206):
    stream = io.BytesIO(data)
    stream.status = status
    stream.headers = {"Content-Range": span}
    return stream


class FetchTest(unittest.TestCase):
    def test_public_ranges(self):
        rows = json.loads(fetch.MANIFEST.read_text())
        self.assertEqual((len(rows), sum(t["bytes"] for t in rows)), (31, 5214301696))
        for t in rows:
            self.assertRegex(t["shard"], r"^model-\d{5}-of-00131\.safetensors$")
            self.assertEqual(t["file"], f"tensors/{t['name']}.bin")
            self.assertEqual(t["end"] - t["start"] + 1, t["bytes"])
            self.assertEqual(t["bytes"], 2 * math.prod(t["shape"]))
            self.assertEqual(t["dtype"], "BF16")
        with patch.object(fetch, "fetch") as download:
            prep.check_source(Path("unused"), fetch=True)
            download.assert_called_once_with(Path("unused"), rows)

    @patch("urllib.request.urlopen")
    def test_choice_required(self, request):
        for flags in ([], ["--mtp", "local", "--fetch-mtp"], ["--fetch"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                prep.main(["--model", "model", *flags])
        request.assert_not_called()

    @patch("urllib.request.urlopen")
    def test_stream_and_retry(self, request):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cache = root / "mtp/source"
            table = root / "mtp-manifest.json"
            rows = [dict(name=name, file=f"tensors/{name}.bin", shard="test", start=start,
                         end=start + len(data) - 1, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
                    for name, start, data in [("mtp.a", 2, b"abcd"), ("mtp.b", 8, b"xy")]]
            table.write_text(json.dumps(rows))
            hashes = {t["name"]: t["sha256"] for t in rows}
            source = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
            request.side_effect = [response(b"abc", "bytes 2-4/12"), response(b"d", "bytes 5-5/12"),
                                   response(b"xx", "bytes 8-9/12"), response(b"xy", "bytes 8-9/12")]
            with patch.object(fetch, "MANIFEST", table), patch.object(fetch, "RANGE_BYTES", 3), \
                    patch.object(prep, "MTP_SOURCE", source):
                with self.assertRaisesRegex(ValueError, "wrong bytes"):
                    prep.prepare_mtp(None, root / "mtp/rt")
                self.assertEqual((cache / "tensors/mtp.a.bin").read_bytes(), b"abcd")
                self.assertFalse((cache / "tensors/mtp.b.bin").exists())
                self.assertFalse((cache / table.name).exists())
                with patch.object(prep, "run") as run, self.assertRaisesRegex(ValueError, "dense.bin"):
                    prep.prepare_mtp(None, root / "mtp/rt")
                self.assertEqual(run.call_args_list[0].args[:3], ("mtp_pack.py", "--src", cache))
                prep.check_source(cache)
                self.assertEqual([c.args[0].get_header("Range") for c in request.call_args_list],
                                 ["bytes=2-4", "bytes=5-5", "bytes=8-9", "bytes=8-9"])
                self.assertTrue(all(c.args[0].full_url == fetch.BASE + "test" for c in request.call_args_list))
                (cache / "tensors/mtp.b.bin").write_bytes(b"zz")
                with self.assertRaisesRegex(ValueError, "move that file aside"):
                    prep.check_source(cache, fetch=True)
                self.assertEqual((cache / "tensors/mtp.b.bin").read_bytes(), b"zz")

    @patch("urllib.request.urlopen")
    def test_refuse_bad_ranges(self, request):
        wrong_length = response(b"abc", "bytes 0-2/10")
        wrong_length.headers["Content-Length"] = "4"
        for bad in [wrong_length, response(b"abc", "bytes 0-2/10", 200), response(b"abc", "bytes 1-3/10"),
                    response(b"abc", ""), response(b"abc", "bytes 0-2/2"),
                    response(b"ab", "bytes 0-2/10"), response(b"abcd", "bytes 0-2/10")]:
            request.return_value = bad
            with self.assertRaises(ValueError):
                fetch.read_range("test", 0, 2, io.BytesIO(), hashlib.sha256())


if __name__ == "__main__":
    unittest.main()
