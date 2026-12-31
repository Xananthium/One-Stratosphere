# Two-pass vocabulary lookup for Flash-Next

`STRATA_Q6_LOOKUP` is an opt-in approximation for the SM86 batch MTP
verifier with a resident, striped 248,320 × 2,560 Q6_K output matrix.
Leave the variable unset for the original projection. This changes the
target distribution and can change generated tokens, even at temperature
zero. Applications that require full logits should leave it unset.

## What changes

1. Center the final Q8_1 activation and map it through two 1,024-column
   half-precision transforms. Accumulate in FP32.
2. For each transform, tabulate the 16 signed sums of each group of four
   coordinates. Four bits of a vocabulary row select one sum. Add the scaled
   estimates from the base and residual planes.
3. Keep 2,048 rows by estimated score, breaking ties by lower token ID.
   Read those rows directly from the original striped matrix. They use the
   native dot products and reduction order. All other logits get a finite
   floor of −3 × 10³⁰ before the normal sampler runs.

An omitted token cannot recover through ordinary sampling or repetition
penalties. Even when the greedy winner survives, the sampling distribution
can change. Indexed replays with an explicit logit bias score the full
vocabulary for that row. Other layouts score the full window when a bias is
active. Bias is applied once, in the existing sampler.

The lookup leaves all layers, cache writes, prefill and draft projections
alone. The head owns 78,039,040 additional device bytes. Each verifier has
its own scratch and cuBLAS workspace. Automatic expert sizing can assign
fewer cache slots to the last GPU. There is no fitting during serving.

## Create and check a pack

Use trusted, model-specific fitted tables. The packer only converts the
tables to the runtime layout. It cannot determine whether a fit is useful.
Pass the absolute byte offset of the first byte of `output.weight` within
the shard, including the GGUF header, tensor directory and alignment.

Both input directories contain little-endian, row-major arrays.

| File | Type and shape | Meaning |
| --- | --- | --- |
| `base.bin` (first directory only) | FP32 [2560] | Shared activation center |
| `transform.bin` | FP16 [2560, 1024] | Input projection |
| `codes.bin` | uint32 [248320, 32] | Coordinate zero is the low bit. One selects the positive sign |
| `row.bin` | FP32 [248320, 2] | Scale and offset added for this plane |

```sh
umask 077
c++ -O3 -std=c++17 -Iengine/include tools/pack_q6_lookup.cpp -o /tmp/pack_q6_lookup
/tmp/pack_q6_lookup "$SHARD" "$OFFSET" "$BASE_DIR" "$RESIDUAL_DIR" "$PACK"
cmake --build build --target q6_lookup_test
build/q6_lookup_test "$PACK" "$SHARD" "$OFFSET" "$ACTIVATIONS" "$WINNERS"
```

Build the test with CUDA and `STRATA_BUILD_TESTS=ON`. Supply at least a
window of public FP32 final activations before native Q8_1 quantization
and, optionally, their native int32 greedy winners. The replay compares
retained scores bit for bit with the striped head, alternates bias on a
captured graph, and reports excluded winners for every supported width.
A clean replay only applies to those inputs.

Keep packs and activations private. The loader checks file size, version,
and fingerprints of the original matrix and packed data. Put the pack's
absolute path in the engine environment as `STRATA_Q6_LOOKUP` and restart.
The load line identifies the pack. The first executed projection logs the
number of screened and dense rows without logging any token IDs.
Unset the variable and restart to restore the original dense projection.
