<h1 align="center">
  <img src="docs/images/one-stratosphere.png" alt="One Stratosphere" width="100%">
</h1>

<p align="center"><b>Long conversations, parallel agents and vision on the GPUs you own.</b></p>
<p align="center">
  <a href="#get-started">Get started</a> ·
  <a href="docs/benchmarks.md">Benchmarks</a> ·
  <a href="docs/serving.md">How it works</a> ·
  <a href="CONTRIBUTING.md">Contribute</a> ·
  <a href="https://digitaldisconnections.com/coffee">Buy us a coffee</a>
</p>

**One Stratosphere** is a multi-GPU inference server from [Digital Disconnections](https://digitaldisconnections.com).
It runs Qwen3.8-Flash-Next with the full expert set in RAM, a shared KV cache
on the GPUs, and one queue for chat, coding agents and images.

Seven clients were already streaming replies from **98K-token histories**
when an eighth client sent a **32,758-token** prompt. The new reply started in
**7.37 seconds**. The other seven delivered **1,277 text updates** during that read.

## On three RTX 3090s

We ran Qwen3.8-Flash-Next GSQ-RCO IQ3_S on three 24 GB cards with 16 conversation
slots. Speeds are in output tokens per second. Totals include the wait for
the first token. The last column measures each reply from its first text
update to its last.

| Conversations | Total on short prompts | Total on 98K follow-ups | Median per reply at 98K |
| ---: | ---: | ---: | ---: |
| 1 | 152.9 | 137.5 | 150.4 |
| 4 | 383.1 | 314.4 | 95.8 |
| 8 | **520.8** | **411.3** | **64.1** |

At eight streams, short-prompt throughput grew from **222.1 to 520.8 tok/s**
and median time to first token fell from **1.60 s to 379 ms**. On eight
98K follow-ups, adaptive drafting brought the median first token from
**1.54 s to 1.26 s** and the 95th percentile gap between updates from
**39.7 ms to 34.4 ms**.

A repeated 108,660-token prompt reused 108,655 tokens and started replying
in **83 ms** at the median.

[See all runs and latency measurements](docs/benchmarks.md) · [Download the CSV](docs/rtx-3090.csv)

## Designed for concurrency

![Three graphics cards process parallel streams of requests](docs/images/three-cards.png)

- **Continuous batching.** New requests join at GPU handoffs. A 45-token
  request took a disconnected client's slot and started replying in
  **1.20 seconds** while seven other prompts were still loading.
- **Vision batching.** Two image requests and two text requests shared
  [one prompt step](docs/benchmarks.md#vision-batching). Each conversation
  keeps its own image embeddings and positions.
- **Simpler setup.** Set the stream count once. The scheduler derives the
  groups, reserves room for active replies and sizes prompt pieces using
  each card’s memory and measured transfer speed.
- **Shared context.** Paged KV grows with each conversation. Branches share
  completed pages and copy a page when a branch writes to it.
- **Live expert ranking.** All 24,576 experts stay in RAM. The cards start
  with 70% in their base cache, use spare KV space for more and adapt as
  requests arrive. [Inspect lifetime counts](docs/serving.md#expert-placement)
  for every expert, including those with zero recorded selections.
- **Adaptive speculative decoding.** Qwen can draft [up to five tokens](docs/benchmarks.md#adaptive-drafting)
  per stream. The GPU stops early when another draft is unlikely to pay
  off. Reusable CUDA graphs verify replies together, and each stream
  keeps its own accepted tokens.

[Why we changed prompt admission](docs/serving.md#why-we-changed-prompt-admission) · [Inside the scheduler](docs/serving.md#how-the-three-cards-work-together)

## Get started

**Two RTX 3090s?** Follow the [experimental 10-stream setup](docs/prepare.md#two-rtx-3090s) after building.

The [three-card setup](docs/prepare.md) uses Linux, Python 3.11 or newer,
CMake 3.24 or newer, Ninja, a C++20 compiler and the CUDA toolkit.
[Download the two IQ3_S shards](docs/prepare.md#download-the-weights) into
`/data/IQ3_S`. Put the vision projector beside them for image requests.

```sh
git clone https://github.com/Xananthium/One-Stratosphere.git
cd One-Stratosphere
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r terminal/requirements.txt
./one-stratosphere build --arch 86
./one-stratosphere prepare --model /data/IQ3_S --fetch-mtp
./one-stratosphere serve --port 8001
```

Preparation fetches the 31 draft tensors from Qwen and builds a 16-stream
profile. [Use a local draft layer](docs/prepare.md#prepare-offline) for an offline install.

Open [chat](http://127.0.0.1:8001/) or point an OpenAI-compatible client at
`http://127.0.0.1:8001/v1`. The same server accepts Anthropic Messages
at `/v1/messages`. [Connect a client and inspect live requests](docs/serving.md#try-the-api).

## Build with us

**Pull requests are welcome.** AI-assisted contributions are welcome too.
Include regression tests that exercise the change and share the commands
you ran. [Start with the contributor guide](CONTRIBUTING.md).

[Buy Digital Disconnections a coffee](https://digitaldisconnections.com/coffee) · [MIT license](LICENSE) · [vLLM credits and license](LICENSES/README.md)

Thanks to **havok2-htwo** for the multi-user work we built on, and to
[Niko1221 and the Strata contributors](https://github.com/Niko1221/Strata)
for the original inference engine.
