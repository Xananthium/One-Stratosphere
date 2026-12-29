"""Offline tests for the local preparation command. All model files are tiny fixtures."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_qwen as prep
from strata_gguf import GGUFWriter


def make_model(folder):
    # A named snapshot points at two blobs. Shard discovery needs the names.
    for i, name in enumerate(prep.MODEL):
        blob = folder / f"blob{i}"
        writer = GGUFWriter(blob, "qwen4exp")
        writer.add_uint16("split.no", i)
        writer.add_uint16("split.count", 2)
        writer.add_int32("split.tensors.count", 5)
        if i == 0:
            writer.add_string("tokenizer.ggml.model", "gpt2")
            writer.add_array("tokenizer.ggml.tokens", ["a", "b", "ab"])
            writer.add_array("tokenizer.ggml.merges", ["a b"])
            writer.add_string("tokenizer.chat_template", "{{ messages }}")
            writer.add_tensor("blk.0.ffn_gate_inp.weight", np.ones((2, 32), np.float32))
            for role in ("gate", "up", "down"):
                writer.add_tensor(f"blk.0.ffn_{role}_exps.weight", np.ones((2, 32, 32), np.float32))
        else:
            writer.add_tensor("per_layer_token_embd.weight", np.ones(32, np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        (folder / name).symlink_to(blob)


class PrepareTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "output"
        self.src = self.root / "draft"
        self.src.mkdir()
        self.rt = self.out / "mtp/rt"

    @patch("urllib.request.urlopen")
    def test_pack_and_reuse(self, request):
        make_model(self.root)
        model = {name: (self.root / name).stat().st_size for name in prep.MODEL}
        first, ple = (self.root / name for name in model)
        runtime = dict.fromkeys(prep.RUNTIME, 1)
        for name in runtime:
            (self.src / name).write_bytes(b"x")
        with patch.object(prep, "MODEL", model), patch.object(prep, "RUNTIME", runtime), \
                patch.object(prep, "PACK", {"experts.bin": 24576, "dense.bin": 128}):
            prep.main(["--model", str(first), "--mtp", str(self.src), "--out", str(self.out)])
            profile = self.out / "server.json"
            args = json.loads(profile.read_text())["args"]
            self.assertEqual(args[args.index("--native") + 1], str(first))
            self.assertEqual(args[args.index("--ple-gguf") + 1], str(ple))
            self.assertTrue((self.rt / "experts.bin").samefile(self.src / "experts.bin"))
            self.assertFalse((self.src / "draft_vocab.bin").exists())
            self.assertEqual((self.rt / "draft_vocab.bin").read_bytes(), prep.VOCAB.read_bytes())
            profile.write_text("{}")
            with patch.object(prep, "run") as run:
                prep.prepare(self.root, self.src, self.out)
                prep.main(["--model", str(self.root), "--fetch-mtp", "--out", str(self.out)])
                run.assert_not_called()
                request.assert_not_called()
            self.assertEqual(profile.read_text(), "{}")
            (self.out / "pack/native_experts.txt").write_text("stale")
            with self.assertRaisesRegex(ValueError, "does not match"):
                prep.prepare(self.root, self.src, self.out)

    def test_source_and_failed_runtime(self):
        raw = self.src / "norm.bin"
        raw.write_bytes(b"\0\0")
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        record = dict(name="mtp.test", sha256=digest, file=raw.name, shape=[1])
        (self.src / "mtp-manifest.json").write_text(json.dumps([record]))
        source = hashlib.sha256(json.dumps({"mtp.test": digest}).encode()).hexdigest()
        with patch.object(prep, "MTP_SOURCE", source):
            prep.check_source(self.src)
            raw.write_bytes(b"xx")
            with self.assertRaisesRegex(ValueError, "wrong bytes"):
                prep.prepare_mtp(self.src, self.rt)
            self.assertFalse(self.rt.exists())
            raw.write_bytes(b"\0\0")
            with patch.object(prep, "run") as run, self.assertRaisesRegex(ValueError, "dense.bin"):
                prep.prepare_mtp(self.src, self.rt)
            self.assertEqual([c.args[0] for c in run.call_args_list], ["mtp_pack.py", "mtp_rt.py"])
            self.assertIn("q2_0", run.call_args_list[0].args)
            self.assertFalse(self.rt.exists())

    def test_missing_shard(self):
        with self.assertRaisesRegex(ValueError, "00001-of-00002"):
            prep.prepare(self.root, self.src, self.out)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
