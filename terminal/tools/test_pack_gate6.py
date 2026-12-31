"""Small, deterministic independent checks of the Gate6 fitter and wire format."""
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

    def test_all_five(self):
        index, ids = [], []
        with (self.root / "dense.bin").open("wb") as f:
            for label in g.READS:
                layer, side = label.split("-")
                data = (self.rng.normal(size=(48, 32)).astype("<f4").view("<u4") >> 16).astype("<u2")
                data[0] = 0
                index.append(f"blk.{layer}.hc_{side}_up.weight 0 4 {f.tell()} {data.nbytes} 0 0 32 48")
                f.write(data.tobytes())
        (self.root / "index.txt").write_text("\n".join(index))
        for label in g.READS:
            raw, up = g.matrix(self.root, label)
            self.assertEqual(raw[:34], bytes(34))
            self.assertFalse(up[0].any())
            ids.append(g.checksum(raw))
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
