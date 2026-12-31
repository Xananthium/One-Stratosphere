# Online substitution of routed experts

This experimental CUDA path changes model outputs, even for greedy decoding. It can damage exact copying, code, instructions and factual details. It is disabled unless `STRATA_EXIT_LEARN` names a writable checkpoint prefix. Use a private directory and a separate prefix for each running server.

## What runs

With pipelined MTP, the indexed resident-first planner and a matching Q6 lookup pack, each GPU stage makes one decision per covered verifier row and layer. A substitution avoids the ten routed experts. The router, shared expert, attention, recurrent state transitions, KV writes, residual path and final sampler still run. An approximate write can affect later layers and later tokens. Speculative verification compares proposals against that same changing target. Acceptance rates cannot establish agreement with the unmodified model.

The indexed plan marks each omitted rank with `0xfffe`. These are excluded from both execution and expert demand statistics. A missing rank still reports an error. The conditional CUDA graph uses the ordinary path when a stage cannot use the resident planner. Long prompt prefill and parked conversation snapshots are distinct from online verifier learning.

## Learning signal

For each coordinate the learner stores a running count, input and output means, centered input energy and input/output cross product. The target is the weighted sum of the ten routed expert outputs before adding the shared expert. A regularized diagonal affine map predicts this contribution from the mixed input. The substitute is divided by the sum of router weights and broadcast to the rank buffers, preserving the normal weighted combine.

For an executed row the GPU computes the candidate first, then observes the actual contribution. Let `E` be the layer's historical mean squared length of observed exact writes and `L` the squared length of the prediction error. The training score is `(E - L) / (E + L)`, initially zero. This rewards small absolute errors relative to a typical write at that layer. It does not measure the change in the winning token. Each layer fits its own score with normalized least mean squares on a unit input direction and an intercept feature of 1/4. The positive forecast, saturated at one, is the substitution probability. A deterministic draw indexed by stage progress, layer, slot and within-slot row decorrelates decisions without consuming sampler randomness.

The action learner uses observed executions in the retained prefix, including its last row. It never treats a substitute as a ground truth label. The response fit uses all observed expert executions, including later rejected draft suffixes. Local prediction errors stay on the stage. The implementation needs no additional vocabulary scan, host-side scoring, or collective reduction. Adjacent counts measure simultaneous substitutions within a stage. They do not establish that the combination was beneficial.

## Checkpoints

```sh
mkdir -p -m 700 "$HOME/strata-exits"
export STRATA_EXIT_LEARN="$HOME/strata-exits/live"
```

For a managed server set the same variable in the engine environment of the active configuration. Keep the existing Q6 pack and Gate6 calibration. The engine binds checkpoints to both identities, the layer interval and the learner version. Start with a fresh prefix when changing those inputs. Each stage owns an atomic file such as `live.0-16`. A startup log line identifies each new or restored stage and its retained count.

Snapshots include aggregate model parameters and statistics. The transient per-row features stay in GPU memory. The files do not contain raw prompts, generated text, token IDs or KV pages. Treat all learned statistics as private. The worker starts saving after 128 evaluated rows and then roughly every 2,048, with a final save on normal destruction. A crash can lose the latest updates. Stage saves are independent. For a consistent export, use a drained or stopped copy and compare row counts. See [transfer and round-trip verification](exits-transfer.md).

## CUDA regression checks

In a CUDA test build, build `exit_routes_test` and `exit_learner_test`. The first replays the indexed plan at multiple widths. The second needs `STRATA_Q6_LOOKUP` and one argument naming a binary file with at least 16 rows of 2,560 finite FP32 activations. Run it in a private writable directory. It checks differently predictable layers, exact prefix accounting, pre-update error, and uninterrupted versus restored state.

Track stable simultaneous decode width, accepted and offered draft counts, substitutions per committed row, exact answers and syntax on comparable prompts. Count full-context handoff recall separately from recall after the summary is reused. Prompt tokens accepted by a server include cached tokens.
