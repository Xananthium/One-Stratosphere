"""Fit five adjacent Flash-Next Q8 gates from private aggregate checkpoints."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

LOW, WIDTH, RANK, KEEP = 320, 10240, 6, 1024
READS = ("45-attn", "45-ffn", "46-attn", "46-ffn", "47-attn")


def checksum(data):
    h = 14695981039346656037
    for byte in data:
        h = (h ^ byte) * 1099511628211 & 0xffffffffffffffff
    return h


def matrix(pack, label):
    """Reproduce fused_gr_quantize_q8_0 from the canonical BF16 dense pack."""
    layer, side = label.split("-")
    name = f"blk.{layer}.hc_{side}_up.weight"
    rows = [s.split() for s in (pack / "index.txt").read_text().splitlines() if s.startswith(name + " ")]
    if len(rows) != 1 or rows[0][2] != "4" or list(map(int, rows[0][7:9])) != [LOW, WIDTH]:
        raise ValueError("expected the Flash-Next BF16 gate up projection")
    offset, size = map(int, rows[0][3:5])
    if offset < 0 or size != LOW * WIDTH * 2:
        raise ValueError("bad up matrix bounds")
    b = np.fromfile(pack / "dense.bin", offset=offset, dtype="<u2", count=LOW * WIDTH)
    if b.size != LOW * WIDTH:
        raise ValueError("truncated up matrix")
    x = (b.astype("<u4") << 16).view("<f4").reshape(-1, 32)
    scales = np.abs(x).max(axis=1, keepdims=True) / np.float32(127)
    inv = np.divide(1, scales, out=np.zeros_like(scales), where=scales != 0)
    values = x * inv
    # roundf rounds halfway away from zero. Promote before adding 0.5.
    q = np.copysign(np.floor(np.abs(values).astype(np.float64) + .5), values).astype("i1")
    half = scales.astype("<f2")
    raw = np.concatenate([half.view("u1"), q.view("u1")], axis=1).tobytes()
    return raw, (q * half.astype(np.float32)).reshape(WIDTH, LOW)


def checkpoint(path):
    # Open once. A concurrent checkpoint can atomically replace the path.
    with path.open("rb") as f:
        header = f.read(24)
        if len(header) != 24 or header[:8] != b"OSG6STA1":
            raise ValueError("invalid Gate6 checkpoint")
        binding, count = struct.unpack_from("<QQ", header, 8)
        size = len(READS) * (LOW + LOW * LOW + WIDTH) + (len(READS) - 1) * LOW * LOW
        sums = np.fromfile(f, dtype="<f8", count=size)
        if count < 128 or len(sums) != size or f.read(1) or not np.isfinite(sums).all():
            raise ValueError("expected at least 128 aligned rows and valid totals")
    return binding, count, sums


def moments(sums, count):
    pos = 0

    def take(*shape):
        nonlocal pos
        n = int(np.prod(shape))
        a = sums[pos:pos + n].reshape(shape) / count
        pos += n
        return a

    gates = [(take(LOW), take(LOW, LOW), take(WIDTH)) for _ in READS]
    cross = [take(LOW, LOW) for _ in READS[1:]]
    for _, second, energy in gates:
        if (energy < 0).any() or not np.array_equal(second, second.T):
            raise ValueError("invalid gate moments")
    return gates, cross


def fit(gate, up):
    """Weighted rank-six regression from moments of real post-SiLU inputs."""
    mean, second, energy = gate
    cov = second - np.outer(mean, mean)
    values, basis = np.linalg.eigh(cov)
    if values[0] < -1e-8 * max(1, values[-1]):
        raise ValueError("invalid covariance")
    root = basis * np.sqrt(np.maximum(values, 0))
    w = up.astype(np.float64)
    avg = w @ mean
    # First-order proxy for the error after sigmoid and multiplication by xn.
    p = 1 / (1 + np.exp(-np.clip(avg, -80, 80)))
    weight = energy * (p * (1 - p)) ** 2
    weight = np.maximum(weight, weight.mean() * .005**2)
    response = w @ root
    eig, axes = np.linalg.eigh(response.T @ (weight[:, None] * response))
    if eig[-RANK] <= np.finfo(float).eps * max(response.shape) * eig[-1]:
        raise ValueError("calibration does not span six directions")
    # PCA of the weighted response without materializing a width² matrix.
    decoder = (response @ axes[:, -RANK:]).T
    encoder = ((decoder * weight) @ w) / eig[-RANK:, None]
    bias = avg - decoder.T @ (encoder @ mean)
    residual = response - decoder.T @ (encoder @ root)
    loss = weight * np.einsum("ij,ij->i", residual, residual)
    keep = np.sort(np.argsort(-loss, kind="stable")[:KEEP])
    loss[keep] = 0
    return (encoder, bias, decoder, keep), float(1 - loss.sum() / eig.sum())


def adjacency(encoders, training, evaluation):
    """Predict each next 6-vector from its predecessor, with a fitted intercept."""
    results = {}
    for i, (left, right) in enumerate(zip(encoders, encoders[1:])):
        a, b = training[0][i][0], training[0][i + 1][0]

        def project(data):
            gates, cross = data
            x, xx, _ = gates[i]
            y, yy, _ = gates[i + 1]
            # Both splits use the training means, including for the null model.
            def center(m, n, u, v, uv):
                return uv - np.outer(u, n) - np.outer(m, v) + np.outer(m, n)
            return (left @ center(a, a, x, x, xx) @ left.T,
                    left @ center(a, b, x, y, cross[i]) @ right.T,
                    right @ center(b, b, y, y, yy) @ right.T)

        xx, xy, _ = project(training)
        coeff = np.linalg.pinv(xx, hermitian=True) @ xy
        xx, xy, yy = project(evaluation)
        total = np.trace(yy)
        gain = np.trace(coeff.T @ (2 * xy - xx @ coeff))
        results[f"{READS[i]} -> {READS[i + 1]}"] = float(gain / total) if total > 0 else None
    return results


def encode(raw, encoder, bias, decoder, keep):
    parts = [np.asarray(a, dtype="<f4") for a in (encoder, bias, decoder, keep)]
    if [a.shape for a in parts] != [(RANK, LOW), (WIDTH,), (RANK, WIDTH), (KEEP,)]:
        raise ValueError("incompatible factor shapes")
    if not all(np.isfinite(a).all() for a in parts):
        raise ValueError("non-finite factors")
    ix = parts[-1]
    if ix[0] < 0 or ix[-1] >= WIDTH or not (np.diff(ix) > 0).all() or not (ix == np.floor(ix)).all():
        raise ValueError("invalid protected rows")
    payload = b"".join(a.tobytes() for a in parts)
    return struct.pack("<8sQQ", b"OSG6Q801", checksum(raw), checksum(payload)) + payload


def calibrate(pack, stats, later=None):
    binding, count, sums = checkpoint(stats)
    training = moments(sums, count)
    report = {"training_rows": count, "weighted_variance_retained": {}}
    blobs, encoders, ids = {}, [], []
    for name, gate in zip(READS, training[0]):
        raw, up = matrix(pack, name)
        factors, retained = fit(gate, up)
        blobs[name] = encode(raw, *factors)
        ids.append(struct.unpack_from("<Q", blobs[name], 8)[0])
        encoders.append(factors[0].astype("<f4").astype(np.float64))
        report["weighted_variance_retained"][name] = retained
    if checksum(struct.pack("<5Q", *ids)) != binding:
        raise ValueError("the five Q8 projections do not match this checkpoint")
    report["training_adjacency"] = adjacency(encoders, training, training)
    if later:
        key, total, updated = checkpoint(later)
        if key != binding or total - count < 128:
            raise ValueError("expected a later cumulative checkpoint with at least 128 new rows")
        evaluation = moments(updated - sums, total - count)
        report["later_rows"] = total - count
        report["later_adjacency"] = adjacency(encoders, training, evaluation)
    return blobs, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="directory containing index.txt and dense.bin")
    parser.add_argument("stats", type=Path, help="immutable copy of stats.bin")
    parser.add_argument("output", type=Path, help="new private directory for the five tables")
    parser.add_argument("--later", type=Path, help="later stats.bin from the same cumulative run")
    args = parser.parse_args()
    blobs, report = calibrate(args.pack, args.stats, args.later)
    summary = json.dumps(report, allow_nan=False, indent=2)
    args.output.mkdir(mode=0o700)
    for name, blob in blobs.items():
        (args.output / (name + ".g6")).write_bytes(blob)
    (args.output / "report.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
