"""Expert profiles for models with different layer and expert counts."""

from pathlib import Path


def neutral_profile_if_other_shape(shipped, first_shard, pack, GGUFFile, say=print):
    """Use a neutral ranking when the model and the shipped expert profile differ in shape."""
    import struct
    try:
        meta = GGUFFile(first_shard).metadata
        n_layer = next(int(v) for k, v in meta.items() if k.endswith(".block_count"))
        n_expert = next(int(v) for k, v in meta.items() if k.endswith(".expert_count"))
        blob = Path(shipped).read_bytes()[:24]
        _ver, have_l, have_e, _slots, _n = struct.unpack_from("<5I", blob, 4)
        if blob[:4] == b"STRP" and (have_l, have_e) == (n_layer, n_expert):
            return Path(shipped)
        out = Path(pack) / f"expert-profile-{n_layer}x{n_expert}.bin"
        if not out.exists():
            ranked = [(layer, e) for e in range(n_expert) for layer in range(n_layer)]
            table = [[-1] * n_expert for _ in range(n_layer)]
            for slot, (layer, e) in enumerate(ranked):
                table[layer][e] = slot
            with open(out, "wb") as f:
                f.write(b"STRP" + struct.pack("<5I", 1, n_layer, n_expert, len(ranked), len(ranked)))
                for layer, e in ranked:
                    f.write(struct.pack("<HH", layer, e))
                for layer in range(n_layer):
                    f.write(struct.pack("<%di" % n_expert, *table[layer]))
        say("  This model's shape differs from Flash-Next, so a neutral expert profile is used.")
        return out
    except (OSError, ValueError, StopIteration, struct.error):
        return Path(shipped)
