# Three RTX 3090s

[One Stratosphere](../README.md) · [Run-by-run CSV](rtx-3090.csv) · [Scheduler](serving.md)

![Three graphics cards sharing many streams](images/three-cards.png)

## The machine

Qwen3.8-Flash-Next GSQ-RCO IQ3_S ran on Linux with an Intel Core i9-10900X,
125 GiB of usable RAM and three 24 GiB RTX 3090s. GPUs 0 and 1 shared
NVLink. The server held all 24,576 experts in 46.84 GiB of pinned RAM.
Auxiliary threads ran on logical CPUs 10–19. The measured server used a
per-layer control vector in projection mode on layers 4–44.

| GPU | Layers | Base experts | Expert weights | KV pool |
| --- | --- | ---: | ---: | ---: |
| 0 | 0–16 | 6,147 | 10.84 GiB | 7,320 MiB |
| 1 | 17–33 | 6,084 | 11.82 GiB | 7,320 MiB |
| 2 | 34–47 | 4,969 | 10.03 GiB | 7,320 MiB |

Each card held 21,294 KV blocks of 128 tokens. Sixteen slots shared the
pool with a 262,144-token limit per conversation. The RAM snapshot cache
had a 20 GiB budget. Four groups each had 16 verifier rows. Qwen's native
draft head used up to five proposals per stream. Automatic prefill fitted
11,008 rows per stage, giving the scheduler 33,024 rows per step.

## What the clients saw

| Input | Streams | Total tok/s | Median tok/s per reply | Median first token | p95 update gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| 76–85 new tokens | 1 | 152.9 | 156.4 | 124 ms | 15.6 ms |
| 76–85 new tokens | 4 | 383.1 | 104.0 | 267 ms | 22.0 ms |
| 76–85 new tokens | 8 | **520.8** | 71.3 | 379 ms | 29.7 ms |
| 98K cached + new turn | 1 | 137.5 | 150.4 | 374 ms | 17.2 ms |
| 98K cached + new turn | 4 | 314.4 | 95.8 | 792 ms | 24.6 ms |
| 98K cached + new turn | 8 | **411.3** | 64.1 | 1,259 ms | 34.4 ms |

Each row pools three bursts of 512 output tokens per reply. Total throughput
divides all output tokens by elapsed wall time, including admission. Per-reply
speed runs from the first streamed text update through the last. The gap
column is the 95th percentile of intervals between text updates in a reply.

### Changes across builds

These build IDs match the [CSV](rtx-3090.csv). Each run used the same short
prompts and fixed seeds on the same cards.

| Serving build | 1 stream | 4 streams | 8 streams | 8-stream first token |
| --- | ---: | ---: | ---: | ---: |
| Initial run · `c79856aae4b3` | 91.5 | 185.6 | 222.1 | 1,596 ms |
| Staged snapshots · `140711a84da8` | 146.7 | 368.4 | 494.8 | 388 ms |
| Transfer-aware scheduler · `81a481e7a83c` | 146.5 | 367.4 | 484.3 | 388 ms |
| [Three drafts · `a6cd47ade25e`](https://github.com/Xananthium/One-Stratosphere/commit/a6cd47ade25eb6ba299eb4160ef65509d6eab1ae) | 147.3 | 367.0 | 490.0 | 379 ms |
| [Adaptive drafting · `663d7a653a5c`](https://github.com/Xananthium/One-Stratosphere/commit/663d7a653a5c64ebdf7add3e22ff80cdc41a3e4f) | 152.9 | 383.1 | **520.8** | **379 ms** |

We also measured three builds on **98K cached histories**.

| Serving build | 1 stream | 4 streams | 8 streams | 8-stream first token |
| --- | ---: | ---: | ---: | ---: |
| Transfer-aware scheduler · `81a481e7a83c` | 131.4 | 320.5 | 379.2 | 1,690 ms |
| Three drafts · `a6cd47ade25e` | 132.5 | 315.7 | 392.5 | 1,536 ms |
| Adaptive drafting · `663d7a653a5c` | 137.5 | 314.4 | **411.3** | **1,259 ms** |

### Adaptive drafting

At eight streams, [adaptive drafting](serving.md#how-each-stream-earns-another-draft)
increased total throughput **6.3% on short prompts** and **4.8% on 98K
follow-ups**. On the long follow-ups the verifier checked 7,803 proposed
tokens across three bursts, down from 10,890 for the same 12,288 output
tokens. The 95th percentile gap between text updates fell from 39.7 to 34.4 ms.

The table counts accepted drafts out of those offered at each position,
pooled across 1, 4 and 8 streams. Only chains that reached a position
contribute to that column. [Download the per-run counts](rtx-3090-drafts.csv).

| Input | First | Second | Third | Fourth | Fifth |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short prompts | 6,424 / 9,231 | 1,814 / 2,914 | 468 / 760 | 142 / 237 | 48 / 82 |
| 98K follow-ups | 6,436 / 9,320 | 1,945 / 3,127 | 579 / 917 | 216 / 312 | 79 / 136 |

The two builds read the same number of new tokens in each paired burst.
Each generated 39,936 tokens across 78 replies. We loaded the histories
one at a time for the adaptive run and timed the follow-ups separately.
We repeated bursts that overlapped other traffic or reused a different
number of tokens.

### Long requests and mixed traffic

On build `a6cd47ade25e`, eight new conversations loaded **784,619 tokens**
in total. The first started replying after **17.33 s**, the median after
**65.97 s** and the last after **113.09 s**. Each requested one
output token. Nine repeats of a separate 108,660-token input reused
108,655 tokens each. Median time to first token was **83 ms**.

Seven warm conversations then generated 512 tokens each. After each had
sent at least 16 updates, the client submitted a 32,758-token prompt asking
for 96 output tokens.

| What the client measured | Staged snapshots | Transfer-aware scheduler | `a6cd47ade25e` |
| --- | ---: | ---: | ---: |
| First token on the new prompt | 8.50 s | 7.36 s | 7.37 s |
| Text updates/s across the seven ongoing replies during the read | 146 | 172 | 173 |
| p95 gap between updates | 139 ms | 109 ms | 108 ms |
| Time for all eight replies | 16.83 s | 14.76 s | 14.48 s |

In a separate eight-client run we disconnected one client after its
first update. A new 45-token request took the same slot and received its
first token **1.20 s** later, while the other seven clients were still
loading prompts. All seven completed their replies.

### Vision batching

On build `a6cd47ade25e`, two clients sent pictures of different numbers.
Two more sent text requests.
The scheduler admitted all four in one step, processing **6,961 prompt rows**
in **2.15 s**. The next step processed 5,811 more prompt rows alongside
87 decode rows. All four clients received their expected numbers. You can
[try an image](serving.md#send-an-image) with the illustration above.

### Q4 attention on the RTX 3090

The [CUDA change](../engine/src/kernels/cuda/qsa_decode_attn.cu) reads both
4-bit values in a byte together and splits the final reduction across
more thread blocks on long drafts. Model weights stayed at IQ3_S.

The [paired CUDA timings](q4-attention.csv) cover 98,161 tokens of history.
The draft head attended to a 32,768-token window. Figures are median
microseconds per operation on one card.

| Operation | Active rows | Paired runs | Original | Updated |
| --- | ---: | ---: | ---: | ---: |
| Draft attention | 1 | 20 | 180.2 | 122.9 |
| Draft attention | 2 | 20 | 327.2 | 229.1 |
| Draft attention | 3 | 20 | 467.5 | 333.3 |
| Draft attention | 4 | 20 | 623.6 | 441.3 |
| Indexed attention | 16 | 11 | 130.6 | 107.5 |
| Score, select and attend | 16 | 15 | 309.8 | 281.6 |

All 1,172 attention merge cases and 48 indexed replays matched their
reference outputs bit for bit.

### How many pieces?

In a separate comparison the seven ongoing replies reused 687,070 tokens
across their histories. We varied the number of pieces for the same
32,757 new rows. Each pass can upload experts while the GPUs compute.

| Pieces | Rows per piece | Expert uploads across three cards | New first token | p95 gap for ongoing replies |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 10,919 | 41.62 GB | 8.73 s | 130 ms |
| 5 | 6,551–6,552 | 55.43 GB | 7.79 s | 120 ms |
| 6 | 5,459–5,460 | 62.82 GB | 7.53 s | 117 ms |
| 8 | 4,094–4,095 | 76.03 GB | 7.21 s | 118 ms |

## Two-pass prompt selection

A synthetic test on one NVIDIA A40 (CUDA 12.8, SM 86) measured scoring
and top-k on the same fragmented slot pages. Each number is the median of
nine CUDA event timings in microseconds per batch. Each timing repeated
the group four times. The two scorers alternated order after warm-up.
One key-norm pass is charged per group, sharing it across eight repeats
of a full batch or charging the entire cost to one short batch.

| History | Rows per batch | Batches per group | 3xTF32 (µs) | Two-pass (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 256 | 8 | 353.93 | 416.66 |
| 65,536 | 256 | 8 | 634.37 | 643.37 |
| 98,304 | 16 | 1 | 144.46 | 434.32 |
| 98,304 | 64 | 1 | 261.50 | 510.40 |
| 98,304 | 256 | 8 | 967.83 | 927.40 |
| 131,072 | 256 | 8 | 1,307.22 | 1,197.46 |
| 196,608 | 256 | 8 | 1,953.43 | 1,699.97 |
| 262,144 | 256 | 8 | 2,602.64 | 2,181.66 |

The test reuses the same synthetic queries within a group. It excludes
the rest of attention, expert transfers, scheduling, prefix reuse and
generation. These times help choose a [trial threshold](serving.md#two-pass-selection-for-long-prompt-reads).
Client latency and throughput require separate serving measurements.

On an idle CUDA device, build with tests enabled. Set the architecture
to match the device. The first run checks IDs, bitwise rescoring and
bounds, including ties and noncontiguous pages. The second checks each
timed case against a contiguous reference before measuring both paged paths.

```sh
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_TESTS=ON
cmake --build build --target qsa_two_pass_parity -j 4
./build/qsa_two_pass_parity
./build/qsa_two_pass_parity --bench
```

### Compact selection and page screening

The original compact implementation at `672c71d` used the same A40
protocol with 256 queries per batch, eight batches per
group and both options enabled gave the following selector times.
The two-pass column without either option comes from a separate run
on the same card. The 3xTF32 column ran paired with the combined path.

| History | Keys | 3xTF32 (µs) | Two-pass (µs) | Two-pass with compact and geometry (µs) |
| ---: | --- | ---: | ---: | ---: |
| 32,768 | Indexer-like | 352.46 | 419.77 | 320.66 |
| 65,536 | Indexer-like | 626.73 | 637.67 | 468.43 |
| 98,304 | Indexer-like | 958.83 | 915.54 | 620.03 |
| 131,072 | Indexer-like | 1,292.05 | 1,188.22 | 766.82 |
| 196,608 | Indexer-like | 1,927.21 | 1,691.67 | 1,047.10 |
| 262,144 | Indexer-like | 2,561.81 | 2,185.13 | 1,318.33 |
| 262,144 | Clustered | 2,534.13 | 2,092.74 | 718.48 |

Those timings predate continuous screening and approximate learning.
The clustered fixture deliberately aligns keys and queries. Dispersed
keys can yield zero page skips while compact selection still cuts work.
At 262,144 history, one 64-query batch took 1,097.62 µs with both options
versus 656.30 µs for 3xTF32. Keep short batches on the original path.

```sh
STRATA_SELECT_COMPACT=1 STRATA_SELECT_GEOMETRY=1 build/qsa_two_pass_parity --bench
ctest --test-dir build -R '^qsa_(two_pass|geometry|compact|learned)_parity$' --output-on-failure
```

### Decode selection and draft replay

On the SM86 indexed Q4 path, the first histogram counts pooled blocks.
Converting the counts to cells requires one adjustment for the last,
possibly partial block. A cutoff in an interior bin fixes the high 12
bits of the selected score. The remaining two radix passes resolve the
low bits. The edge bins cover multiple prefixes and retain all three
passes. Equal scores still select cells in source order.

A batched draft now reads cell `n_kv - width + j` directly. Window size,
page mapping, and the target model's context are unchanged. Four draft
chains carry at most eight prefix probabilities each. Within a chain
they can only decrease. Interleaving them gives an array already ordered
at gap four. The [gap-order lemmas](https://github.com/constantterm/gln/blob/9924a353b78b2920c20fdf585ae0e302d6206451/ForMathlib/Circuit/Shellsort.lean#L35-L70)
give a seven-pass merge for the marginal draft probability. Each pass
at gap h uses the previously established orders at 2h and 3h. This
changes how the draft budget threshold is computed, preserving the
existing acceptance policy.

On a CUDA build with conditional graph support, run
`ctest --test-dir build -R '^(indexed_qsa_test|mtp_adaptive_draft_test)$' --output-on-failure`.
The tests include every Boolean threshold pattern of four eight-position
chains, replay with changing lengths, partial tails, ties, and comparison
with explicit window IDs. Use measured token deltas over intervals with
the same live decoding slots to report throughput at a given concurrency.

## Repeat the runs

Use an idle server with eight available slots and an empty prompt cache.
The history workload uses eight bundled public excerpts. Run it once per
fresh cache so the first burst measures cold input.

```sh
./one-stratosphere bench http://127.0.0.1:8001 --workload short --json short.json
./one-stratosphere bench http://127.0.0.1:8001 --workload history --json history.json
```

The short workload warms eight slots, then runs 1/4/8, 4/8/1 and 8/1/4
streams. The history workload primes eight long conversations with one
output token each. Follow-ups append an acknowledgement and a writing
task in rounds of 1/4/8, 8/4/1 and 8/1/4 streams. Both use
`897623 + 100 × round + stream` for sampling, starting from zero, with
thinking disabled. The client checks server totals and rejects mixed traffic.
