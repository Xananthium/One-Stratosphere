# Calibrating consecutive hyper-connection reads

Gate6 is an opt-in, lossy experiment in the Flash-Next decode verifier. It
covers attention and feed-forward reads in layers 45 and 46, then the attention
read in layer 47. All five must run on one stage. The model still evaluates
attention, the experts and every layer. Prefill and the KV layout are unchanged.

The standard Q8 gate projects a 320-element post-SiLU vector into 10,240
logits. For each read, Gate6 keeps 1,024 high-error rows on the original
projection. The other 9,216 use a learned 320-to-6 projection followed by six
coefficients and a bias per output. Changes can propagate through all subsequent
layers and affect sampling, speculation and cached state. The active tables are
part of the session fingerprint. A pack change can cause cold cache misses.

## Collect and fit

Use a single-target CUDA SM86 build with native Flash-Next dense weights,
fused GR and `STRATA_HC_Q8=1`. Both Gate6 settings are off by default.

1. Set `STRATA_HC_GATE6_LEARN` in the engine environment to an absolute,
   private directory dedicated to this model and process. Start the server.
   With just this setting the original Q8 computation supplies the live inputs.
2. After at least 128 accepted samples, copy `stats.bin` to a new private
   file. More diverse inputs improve coverage. Use the same model's BF16
   dense pack to reconstruct the Q8 matrices. Fit outside the serving loop.

   ```sh
   umask 077
   cp "$STRATA_HC_GATE6_LEARN/stats.bin" first.bin
   # After at least 128 additional rows, score the old fit on new rows.
   python3 terminal/tools/pack_gate6.py "$DENSE_PACK" first.bin gate6-v1 \
     --later "$STRATA_HC_GATE6_LEARN/stats.bin"
   ```

3. Set `STRATA_HC_GATE6` to the absolute path of the new directory and
   restart the engine. It checks all five files and the Q8 up matrices.
   Leave learning enabled to keep collecting inputs. The process holds one
   immutable set of tables until restart. To refit, take a newer snapshot and
   use a fresh output directory. Unset both variables to return to stock Q8.

The sampler takes every 17th evaluated row per verifier. A row can be a
proposal that is later rejected. The same ordinal must be present at all five
reads. Under contention the bounded worker queue can drop complete samples.
The worker checkpoints cumulative sums, second moments, normalized residual
energies and adjacent cross-products every 128 accepted rows. Normal shutdown
also flushes a partial interval once the first checkpoint exists. Use one writer
per directory. Keep all snapshots, reports and fitted tables private. They
contain information derived from workloads even though the collector writes
no individual activation rows, token IDs or prompt text.

## Reading the report

The fit minimizes a weighted squared logit error before selecting protected
rows. The weights approximate sensitivity using the sigmoid slope at the mean
logit and the mean squared normalized residual. `weighted_variance_retained`
uses that proxy, including the rescued rows. Check output quality separately.

For each neighboring pair, fit an affine map between the two six-dimensional
codes. The score is one minus the squared prediction error divided by the
error of predicting the next code's training mean. A negative score means
the mean did better. `training_adjacency` uses the fit rows. `later_adjacency`
subtracts the old totals from a later cumulative checkpoint and evaluates
the original coefficients on the difference. Use checkpoints from the same
uninterrupted accumulation history, in order. Consecutive rows can share a
conversation. This measures predictability at the observed gates and does
not establish that bypassing a layer preserves the answer.

## Verification

Run `./tools/check` for loader, checkpoint and fitter tests. Build and run
`gate6_test` on SM86 for synthetic CPU-reference comparisons, Q8_1 output,
wide slices, aligned five-read CUDA graph replay and isolated timings.
Measure service latency, concurrent decode throughput and quality separately.
