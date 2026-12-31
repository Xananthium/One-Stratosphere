# Set up One Stratosphere on RTX 3090s

[One Stratosphere](../README.md) · [Serving text and images](serving.md) · [Measured hardware](benchmarks.md#the-machine)

We use three 24 GB RTX 3090s, 128 GB of system RAM and Linux. Build with
Python 3.11 or newer, CMake 3.24 or newer, Ninja, a C++20 compiler and the
CUDA toolkit. The [build commands](../README.md#get-started) use CUDA
architecture 86 for the 3090.

## Download the weights

The [two IQ3_S files](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S)
and the [vision projector](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/blob/ed59f92082b1e93c0e96d60a8b11aab089b52f09/mmproj-Qwen3.8-Flash-Next-BF16.gguf)
take 84.5 GB. Allow another 59 GB for the local pack, the draft layer and
its source tensors. Keep the original files in place.

Set `dir` to a writable directory. The last download enables images.

```sh
dir=/data/IQ3_S
base=https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09
mkdir -p "$dir"
for part in 00001 00002; do
  name=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-$part-of-00002.gguf
  curl -fL --retry 3 -C - "$base/IQ3_S/$name" -o "$dir/$name"
done
name=mmproj-Qwen3.8-Flash-Next-BF16.gguf
curl -fL --retry 3 -C - "$base/$name" -o "$dir/$name"
```

| File | Bytes |
| --- | ---: |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 54,817,524,224 |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` | 28,800,138,432 |
| `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | 907,543,008 |

## Two RTX 3090s

After building and downloading the same IQ3_S shards, run these commands
instead of the three-card commands below. This is an **untested starting
point** for two 24 GB cards. The full expert set still needs host RAM.

```sh
./one-stratosphere prepare --model /data/IQ3_S --fetch-mtp --cards 2
./one-stratosphere serve --config models/iq3_s/server-2x3090.json --port 8001
```

The profiles share the model pack and draft weights. Each has its own
configuration and learned routing and selection files. Keep the explicit
`--config` when restarting on two cards.

| Setting | Two cards (suggested) | Three cards (production) |
| --- | --- | --- |
| GPU IDs | 0, 1 | 0, 1, 2 |
| Layer boundaries | Automatic | 17, 34 |
| Concurrent and cached conversation slots | 10 each | 16 each |
| KV pool per GPU | 7,320 MiB | 7,320 MiB |

Both [generated profiles](../terminal/tools/one_profile.py) keep Q4_0 KV,
262,144 maximum context tokens, automatic expert caching and prefill,
MTP drafting, and vision when the projector is present. Both enable learned
selection, compact geometry and two-pass selection with thresholds of
8,192 tokens and 8 batches. Existing JSON files are preserved. To refresh a
profile, move its JSON file aside before preparing again.

Our production host also uses these machine-specific entries in the
`args` array. We leave them out of both defaults. Only add CPU affinity
if those cores are available, and supply your own matching control vector
if you want the same projection.

```json
[
  "--aux-cpus", "2-19",
  "--control-vector", "/data/Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf",
  "--control-vector-layer-range", "4", "44", "--cvec-mode", "project"
]
```

## Prepare the model

Run from the cloned repository with the Python environment active.

```sh
./one-stratosphere prepare --model /data/IQ3_S --fetch-mtp
./one-stratosphere serve --port 8001
```

The first command reads the GGUF shards locally. For native multi-token
prediction (MTP), it downloads 5.21 GB across 31 tensors from a
[pinned Qwen checkpoint](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540).
Each request reads a byte range. The downloader checks the range and
verifies every tensor against the [published SHA-256 values](../terminal/data/mtp-manifest.json).
The main model stays IQ3_S. The draft layer uses Q2_0 for its routed experts.

The default output is `models/iq3_s`. The server uses `pack/`, `mtp/rt/`
and `server.json`. The verified draft sources stay in `mtp/source/`.
Repeat the same command after an interruption. It reuses completed
tensors and pack layers, and preserves an existing profile and learned
expert counts. Use a separate `--out` directory for different weights.

### Add vision later

Place the projector alongside both shards. To generate a fresh vision profile,
move the text profile to a new filename first. The existing pack and draft
layer are reused. Copy any custom settings into the new profile before serving.

```sh
mv -i models/iq3_s/server.json models/iq3_s/text-only.json
./one-stratosphere prepare --model /data/IQ3_S --fetch-mtp
```

The original profile still works with `serve --config models/iq3_s/text-only.json`.
[Send a request with a picture](serving.md#send-an-image).

## Prepare offline

Use `--mtp` in place of `--fetch-mtp` to work entirely from local files.

```sh
./one-stratosphere prepare --model /data/IQ3_S --mtp /data/mtp/rt
```

Choose any one of the following inputs.

- A ready runtime directory with `experts.bin`, `dense.bin` and `dense.txt`.
  Preparation links these files and supplies the bundled draft vocabulary.
  Leave the linked directory in place.
- A Q2_0 MTP GGUF produced by [the packer](../terminal/tools/mtp_pack.py).
- A directory with `mtp-manifest.json` and its 31 BF16 tensor files from
  the pinned checkpoint. Preparation verifies their hashes before packing.
