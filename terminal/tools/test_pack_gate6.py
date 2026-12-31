"""Small, deterministic independent checks of the Gate6 fitter and wire format."""
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from terminal.tools import pack_gate6 as g


class GateTests(unittest.TestCase):
    def setUp(self):
        dims = patch.multiple(g, LOW=32, WIDTH=48, KEEP=4)
        dims.start()
        self.addCleanup(dims.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rng = np.random.default_rng(7)

    def test_rank_six_with_offset(self):
        w = self.rng.normal(size=(48, 32))
        x = self.rng.normal(size=(180, 6)) @ self.rng.normal(size=(6, 32)) * .01 + .1
        moment = x.mean(0), x.T @ x / len(x), np.ones(48)
        (a, b, d, keep), fraction = g.fit(moment, w)
        np.testing.assert_allclose((x @ a.T) @ d + b, x @ w.T, atol=1e-10)
        self.assertAlmostEqual(fraction, 1)
        with self.assertRaises(ValueError):
            g.fit((np.zeros(32), np.eye(32), np.zeros(48)), w)
        with self.assertRaises(ValueError):
            g.encode(b"", a, b, d, keep * 0)

    def test_held_out_forecast(self):
        # Transfer reverses sign on the second split. Re-fitting there would
        # incorrectly report a perfect score instead of a negative one.
        encoders = [np.eye(6, 32)] * 5
        gates = [(np.zeros(32), np.eye(32), np.ones(48))] * 5
        train = gates, [np.eye(32)] * 4
        later = gates, [-np.eye(32)] * 4
        self.assertEqual(list(g.adjacency(encoders, train, train).values()), [1.] * 4)
        self.assertEqual(list(g.adjacency(encoders, train, later).values()), [-3.] * 4)
        independent = gates, [np.zeros((32, 32))] * 4
        self.assertEqual(list(g.adjacency(encoders, independent, independent).values()), [0.] * 4)
        # A learned identity doubles MSE when evaluated on unrelated inputs.
        self.assertEqual(list(g.adjacency(encoders, train, independent).values()), [-1.] * 4)
        # A two-unit shift in just the second read leaves squared error 4.
        # Centering on the later mean would hide this shift altogether.
        drift = 2 * np.eye(32)[0]
        moved = drift, np.eye(32) + np.outer(drift, drift), np.ones(48)
        later = [gates[0], moved], [np.eye(32)]
        pair = next(g.projected_pairs(encoders[:2], train, later))
        self.assertAlmostEqual(g.forecast(*pair), 1 - 4 / 10)

    def write_pack(self, reads):
        index, ids = [], []
        with (self.root / "dense.bin").open("wb") as f:
            for label in reads:
                layer, side = label.split("-")
                data = (self.rng.normal(size=(48, 32)).astype("<f4").view("<u4") >> 16).astype("<u2")
                data[0] = 0
                index.append(f"blk.{layer}.hc_{side}_up.weight 0 4 {f.tell()} {data.nbytes} 0 0 32 48")
                f.write(data.tobytes())
        (self.root / "index.txt").write_text("\n".join(index))
        for label in reads:
            raw, up = g.matrix(self.root, label)
            self.assertEqual(raw[:34], bytes(34))
            self.assertFalse(up[0].any())
            ids.append(g.checksum(raw))
        return ids

    def test_all_five(self):
        ids = self.write_pack(g.READS)
        key = g.checksum(struct.pack("<5Q", *ids))

        def write(n, binding=key):
            x = self.rng.normal(size=(256, 32))[:n]
            t = [x.sum(0), x.T @ x, np.ones(48) * n] * 5 + [x.T @ x] * 4
            path = self.root / str(n)
            path.write_bytes(struct.pack("<8sQQ", b"OSG6STA1", binding, n) +
                             b"".join(a.astype("<f8").tobytes() for a in t))
            return path

        self.rng = np.random.default_rng(19)
        # Create a nested pair of cumulative checkpoints.
        before = write(128)
        self.rng = np.random.default_rng(19)
        after = write(256)
        blobs, report = g.calibrate(self.root, before, after)
        self.assertEqual(report["later_rows"], 128)
        self.assertEqual(len(report["later_adjacency"]), 4)
        for name, fingerprint in zip(g.READS, ids):
            blob = blobs[name]
            self.assertEqual(struct.unpack_from("<8sQQ", blob), (b"OSG6Q801", fingerprint, g.checksum(blob[24:])))
        with self.assertRaises(ValueError):
            g.calibrate(self.root, before, before)
        with self.assertRaises(ValueError):
            g.calibrate(self.root, write(128, key + 1))
        with self.assertRaises(ValueError):
            g.checkpoint(write(127))
        after.write_bytes(after.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            g.checkpoint(after)

    def test_survey(self):
        reads = [f"{i}-{side}" for i in range(34, 48) for side in ("attn", "ffn")]
        ids = self.write_pack(reads)
        binding = g.checksum(struct.pack("<28Q", *ids))
        # Every other read reverses and doubles on the second half, giving
        # different errors relative to each direction's target variance.
        x = self.rng.normal(size=(128, 6))
        x -= x.mean(0)
        rows = []
        for i in range(28):
            y = x @ self.rng.normal(size=(6, 32)) * .01
            rows.append(np.vstack([y, -2 * y if i % 2 else y]) + i * .001)

        def write(n, key=binding):
            gates = [a[:n] for a in rows]
            totals = [v for a in gates for v in (a.sum(0), a.T @ a, np.ones(48) * n)]
            totals.extend(a.T @ b for a, b in zip(gates, gates[1:]))
            path = self.root / f"{n}-{key}"
            path.write_bytes(struct.pack("<8sQQ", b"OSG6SV01", key, n) +
                             b"".join(v.astype("<f8").tobytes() for v in totals))
            return path

        before, after = write(128), write(256)
        output = self.root / "survey"
        argv = ["pack_gate6.py", "--survey", str(self.root), str(before), str(output)]
        with patch("sys.argv", argv), patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                g.main()
        self.assertFalse(output.exists())
        with patch("sys.argv", argv + ["--later", str(after)]), patch("builtins.print"), \
                patch.object(g, "encode", side_effect=AssertionError("survey made a pack")):
            g.main()
        self.assertEqual(list(output.iterdir()), [output / "report.json"])
        self.assertEqual(output.stat().st_mode & 0o077, 0)
        report = json.loads((output / "report.json").read_text())
        self.assertEqual((report["training_rows"], report["later_rows"]), (128, 128))
        self.assertEqual(list(report["weighted_variance_retained"]), reads)
        np.testing.assert_allclose(list(report["weighted_variance_retained"].values()), 1)
        for i, (a, b) in enumerate(zip(reads, reads[1:])):
            pair = f"{a} -> {b}"
            forward, reverse = (-8., -1.25) if i % 2 else (-1.25, -8.)
            self.assertAlmostEqual(report["training_adjacency"][pair], 1.)
            self.assertAlmostEqual(report["later_adjacency"][pair], forward)
            self.assertAlmostEqual(report["later_reverse_adjacency"][f"{b} -> {a}"], reverse)
            self.assertAlmostEqual(report["canonical"][pair]["later_correlation"], -1.)
            self.assertAlmostEqual(report["canonical"][pair]["later_forward_r2"], forward)
            self.assertAlmostEqual(report["canonical"][pair]["later_reverse_r2"], reverse)
        with self.assertRaises(ValueError):
            g.checkpoint(before)
        with self.assertRaises(ValueError):
            g.survey(self.root, before, write(255))
        with self.assertRaises(ValueError):
            g.survey(self.root, before, write(256, binding ^ 1))
        with self.assertRaises(ValueError):
            g.survey(self.root, write(128, binding ^ 1), write(256, binding ^ 1))

    def test_canonical_frozen_direction_and_scale(self):
        # The dominant training pair joins different coordinates. Later it
        # loses to a new perfect direction. Neither axis nor slope may adapt.
        x = np.diag([4., 1.])
        y = np.diag([1., 9.])
        train = x, np.array([[0., 3.], [.1, 0.]]), y
        later = 4 * x, np.array([[0., -6.], [2., 0.]]), y
        scores = g.canonical(train, later)
        self.assertAlmostEqual(scores["training_correlation"], .5)
        self.assertAlmostEqual(scores["later_correlation"], -.5)
        self.assertAlmostEqual(scores["later_forward_r2"], -2.)
        self.assertAlmostEqual(scores["later_reverse_r2"], -.3125)
