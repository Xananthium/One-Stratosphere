# Transfer routed expert learning between pipeline layouts

Run the utility on a consistent, offline copy of the stage checkpoints. It uses the same v2 action payload, OSEXIT01 file header and checkpoint key as the CUDA learner. The host must be little-endian POSIX with a C++17 compiler and a destination filesystem that supports hard links. It does not require CUDA.

The lab split uses layers 0–23 and 24–47. The home split uses 0–16, 17–33 and 34–47. Pass each file prefix without its layer suffix. Use a fresh destination prefix in a private directory. The tool never replaces an existing file.

```sh
c++ -O2 -std=c++17 -Iengine/include tools/repartition_exits.cpp -o /tmp/repartition_exits
/tmp/repartition_exits --from lab --src "$LAB_PREFIX" --dst "$HOME_PREFIX" \
  --q6 "$STRATA_Q6_LOOKUP" --source-gate none
```

Use `none` only for a source trained without Gate6. Otherwise pass the source Gate6 directory. The tool checks the Q6 table payload and binds both the recorded output-weight fingerprint and the payload fingerprint to each input and output. The engine checks the actual output weights when it loads the model.

By default the destination inherits the source Gate6 identity. If you intend to change calibration, add `--target-gate "$STRATA_HC_GATE6" --allow-gate-change` or `--target-gate none --allow-gate-change`. This rebinds the existing coefficients without recalibrating them. Check the outputs on the destination model before relying on its predictions.

The file ending in `.provenance` is published last. It records the identities, change flag and payload fingerprints of the transfer. Each layer keeps its classifier, response counts and running moments bit for bit. Stage telemetry restarts at zero because the original joint histograms cannot be divided at new boundaries. The tool writes no request data, pending rows or model weights. Keep all learner files private.

## Round-trip regression

For lab inputs without Gate6, run the conversion above then the following commands. Substitute the original Gate6 directory for `none` in both commands if applicable. This check assumes an unchanged calibration, a fresh reverse prefix and no intervening training.

```sh
/tmp/repartition_exits --from home --src "$HOME_PREFIX" --dst "$RETURN_PREFIX" \
  --q6 "$STRATA_Q6_LOOKUP" --source-gate none
python3 - "$LAB_PREFIX" "$RETURN_PREFIX" <<'PY'
import pathlib, sys
for suffix in ('.0-23', '.24-47'):
    src, dst = [pathlib.Path(p + suffix).read_bytes() for p in sys.argv[1:]]
    assert len(src) == len(dst) == 32 + 2704544
    assert src[:24] == dst[:24]             # version, key and size
    assert dst[32:32+608] == bytes(608)     # new telemetry
    assert src[32+608:] == dst[32+608:]     # classifier and response state
PY
```

To transfer back from a home layout, use `--from home`. Starting the engine with the new prefix begins online updates and changes the recorded fingerprints.
