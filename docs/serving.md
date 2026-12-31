# Serving long conversations

[One Stratosphere](../README.md) · [Setup](prepare.md) · [Benchmark data](benchmarks.md)

## Why we changed prompt admission

The original design made a sensible tradeoff for someone chatting on a single
GPU. It served one request by default. With batching enabled, several replies
could decode together. It admitted prompts one at a time, using the same
chunk boundaries as a solo read to preserve the order of the arithmetic.
Byte-identical repeats required additional controls for caching, routing
and sampling.

Our workload is several agents sharing three GPUs. A short tool result can
arrive while another agent is loading 98,000 tokens. Keeping the original
admission order could leave that short turn waiting behind the long read.

One Stratosphere schedules the outstanding work across conversations.
A prompt can finish and start generating while its neighbors keep loading.
Each stream owns its sampling state. We test the math of optimized kernels
against reference outputs and test the scheduler for progress, cancellation
and isolation between conversations.

## How the three cards work together

1. **Reserve the next replies.** Running decoders get rows first. The
   scheduler spends the remaining budget on uncached prompt tokens.
2. **Pack the reads.** Text and image prompts can enter the same step.
   Each request retains its own image embeddings, positions and cache keys.
   The next group can enter GPU 0 while GPUs 1 and 2 finish earlier work.
3. **Choose the split.** The [planner](../engine/include/strata/program/prefill_step.hpp)
   accounts for checkpoint boundaries, transfer time on each card and
   the cost of each pass. Smaller pieces can overlap more work.
4. **Verify drafts together.** Qwen's draft head can propose up to five
   tokens per stream. Each stream accepts its own prefix. CUDA graphs reuse
   the same row buffers across requests.
5. **Reuse state.** The KV cache grows in pages. Branches can share completed
   pages. A write to a shared tail gets a private page. Idle conversations can
   move to the RAM cache with their recurrent state and draft history.

### One setting per decision

The prepared profile sets `parallel` to 16. The engine plans four groups
of four streams. Each group has 16 verifier rows. Its starting budget is
one current token and three drafts per stream. A stream can use spare rows
for a fourth or fifth draft. Change `parallel` to choose the number of
simultaneous streams, or use `--parallel` for one launch. The scheduler
recalculates the groups.

Conflicting explicit stream counts and incompatible group sizes are reported
at startup. A single `drafting` choice selects the proposer. The supplied
profile uses native MTP. Automatic prefill fits each stage and charges
running decode work before admitting more prompt tokens.

### Two-pass selection for long prompt reads

The CUDA prompt scorer can screen blocks with a cheaper TF32 pass, then
rescore blocks near the selection boundary with the original 3xTF32
arithmetic. Ambiguous tiles get a full rescore. This affects which scores
are recomputed during prefill. Decode and draft verification are unchanged.

Computing the key norms once per slice is expensive for short follow-ups.
For a conservative trial on Ampere, add these entries to the existing
`env` object in a prepared server profile and restart the engine.

```json
{
  "STRATA_SELECT_TWO_PASS": "1",
  "STRATA_SELECT_TWO_PASS_MIN": "24576",
  "STRATA_SELECT_TWO_PASS_MIN_BATCHES": "8"
}
```

Each full batch has 256 new rows. Its last row must see at least 24,576
index blocks, including the tail, about 98K tokens of history. One slice
must have eight such batches to pay for the norms. A partial final batch
uses the original scorer. The scheduler never adds another conversation's
rows to meet this minimum.

Two-pass selection is off by default. With only `STRATA_SELECT_TWO_PASS=1`,
the existing 4,096-block minimum applies and partial batches can qualify.
A zero or absent batch minimum preserves that behavior. Set the main switch
to `"0"` and restart to disable it. The engine reports actual calls under
`two-pass QSA select` on supported CUDA prompt paths. A short request may
never produce this line. See the [paired measurements](benchmarks.md#two-pass-prompt-selection).

#### Reusing candidates and screening key pages

On CUDA SM 80 and later, two independent options build on two-pass
selection. Both default to off. For a full-batch profile like the
[synthetic run](benchmarks.md#compact-selection-and-page-screening), use

```json
{
  "STRATA_SELECT_TWO_PASS": "1",
  "STRATA_SELECT_TWO_PASS_MIN": "8192",
  "STRATA_SELECT_TWO_PASS_MIN_BATCHES": "8",
  "STRATA_SELECT_COMPACT": "1",
  "STRATA_SELECT_GEOMETRY": "1"
}
```

Compact selection carries only possible winners into the final weighted
top-k. It reuses the output row, then emits cells in ascending order.
Full rescoring sends the affected tile to the regular wide selector.
This path needs space for 2,049 output IDs per query and a score stride
of at most 65,600 blocks. Larger capacities retain regular selection.

Geometry scores one anchor per 32 complete keys. For each query it
bounds how much any key can improve on the anchor. It skips the shared
key load only when every live query in the tile proves the page strictly
below its own cutoff. Ties stay eligible. A partial page still gets
scored. The kernel selects the exact rank over all complete page lower
bounds. A 2,051-cell row needs 17 witnesses. Screening continues on every
eligible batch, even if earlier batches skipped nothing. Geometry borrows
prefill scratch and the original scorer runs when the buffers cannot fit.

The engine reports each screen, rows with zero cutoffs, unavailable
bounds, pre-vote exclusions and actual skips. The exact diagnostic
comparison reports checked scores separately.

#### Learning which pages to omit

**Approximate selection can change answers.** It is opt-in. With
two-pass and geometry enabled, add `STRATA_SELECT_LEARNED=1` and set
`STRATA_SELECT_PROFILE` to a writable, model-specific path outside the
repository. Keep a separate profile for each model, layer split and
device ordering. The single-GPU exact comparison mode disables predictions.

One rotating 16-row tile per batch of at least 32 rows still sees all keys.
The other tiles can skip the non-anchor keys on predicted low-yield pages.
A page with a score above the strongest anchor on a sampled row is promoted
before the other tiles run. The sample does not cover the other rows, so
a key important only to another query can still be missed.

Each layer and conversation slice maintains its own page history. For each
GPU, indexer layer, history length range and past selection rate range,
the engine learns how many non-anchor cells the next sampled tile selects
per page. It spends a predicted loss budget of one pooled block (four
cells) per query, starting with the lowest measured cost. Actual loss can
be higher. It observes the full sample even for pages the predictor would
have skipped. Geometry and prediction counters are separate. Subtract
restored page tiles from learned skips to account for full rescoring.
Sampled misses are counterfactual cell omissions on the audit tile.
They are not a measurement of answer quality or loss on unsampled rows.

Only aggregate observation counts and selected-cell totals persist in
`<base>.gpuN`. The engine reloads them at the first eligible preparation,
replaces the file at the existing end-of-prefill stats boundary, and
keeps the first snapshot of each UTC day in `<base>.gpuN.history/`.
An invalid file stays intact while learning continues in memory.
Without a path the predictor learns in memory for this process only.

### How each stream earns another draft

Suppose four streams need their current token plus 5, 3, 2 and 2 drafts.
That fills all 16 rows. The scheduler can verify them in one pass. If the
next chain cannot fit, it stays intact for a later pass.

The [scheduler](../engine/include/strata/spec/adaptive_verification.hpp)
estimates how many accepted tokens each extra row will buy. A fifth token
only helps if all five are accepted, so it multiplies the conditional
probabilities along each chain. It ranks the prefixes, accounts for the
cost of each extra draft step and chooses the best estimated output per
millisecond. The GPU checks fresh confidence before it continues drafting.

We adapted [vLLM's estimator and budget calculation](../LICENSES/README.md)
to the three-stage pipeline. The server starts from measured costs and
updates them during requests. The [estimator](../engine/include/strata/spec/acceptance_estimator.hpp)
learns from accepted drafts and the first rejection, refitting every 100
scored batches. Startup needs no extra profiling run.

The About tab and `/metrics` field `engine.batch_mtp_drafts` show the
active ceiling. The engine log reports accepted and offered counts in
`by_position` order. An explicit `strata_tune.spec_min_p` gives that single
request a fixed draft threshold. [See the measured counts](benchmarks.md#adaptive-drafting).

### Expert placement

All 24,576 experts stay in pinned RAM. Each GPU gets a ranked base cache.
Free KV pages can hold extra experts until a conversation needs them.
On a miss the GPU can discard the old copy and load the incoming expert
from RAM. The live ranking adapts during serving. Repeated launches use
the saved profile and cumulative routing counts in the model directory.

The default profile writes `models/iq3_s/expert-profile.bin.routes.csv`.
Each row identifies one layer and expert. `rank` orders all pairs by
decode and verification traffic. `layer_rank` and `prefill_layer_rank`
show how often that expert is selected relative to its neighbors in the
same layer. `resident` is 1 when the expert has an assigned GPU slot.

To list the layer and expert IDs with zero recorded selections during
both generation and prompt processing, run

```sh
awk -F, 'NR > 1 && $4 == 0 && $8 == 0 {print $2, $3}' models/iq3_s/expert-profile.bin.routes.csv
```

`expert-profile.bin.history/` holds the first snapshot saved each UTC day.
To measure usage between snapshots, match rows by `layer` and `expert_id`
and subtract `decode_verify_routes` and `prefill_routes` separately. Ranks
can change between saves.

## Try the API

Start the [prepared profile](prepare.md) with `./one-stratosphere serve --port 8001`.
Open [chat](http://127.0.0.1:8001/) or send a streaming request.

```sh
curl -N http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next-IQ3_S","messages":[{"role":"user","content":"Explain continuous batching in two sentences."}],"stream":true}'
```

| Endpoint | What to look for |
| --- | --- |
| `GET /health` | Service status |
| `GET /v1/models` | The configured model ID |
| `GET /v1/load` | Free, busy and waiting slots |
| `GET /metrics` | Prompt progress, expert placement, effective slots and groups |
| `POST /v1/chat/completions` | OpenAI-style messages, tools and images |
| `POST /v1/messages` | Anthropic-style messages, tools and images |

During a read, `live.slots[].prompt_read` advances after a piece finishes
on all stages. `reused` counts the prefix supplied from cache. On a
108,660-token request we saw 20 intermediate updates before generation.

### Send an image

With the [vision profile](prepare.md#download-the-weights) running, try the
three-card illustration in this repository. The client sends the image inline.

```python
import base64
from pathlib import Path
import requests

base = "http://127.0.0.1:8001/v1"
model = requests.get(f"{base}/models").json()["data"][0]["id"]
png = base64.b64encode(Path("docs/images/three-cards.png").read_bytes()).decode()
content = [
    {"type": "text", "text": "How many graphics cards do you see?"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
]
reply = requests.post(f"{base}/chat/completions", json={
    "model": model, "messages": [{"role": "user", "content": content}],
})
reply.raise_for_status()
print(reply.json()["choices"][0]["message"]["content"])
```
