# Prepare local Qwen files

Run from the repository root with the model files already on disk. Preparation
uses the CPU, NumPy and `regex`. It makes no network requests.

```sh
./one-stratosphere prepare --model /data/IQ3_S --mtp /data/mtp/rt
```

Keep both shards from `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` in one
directory with their original names. Pass that directory or the first shard
to `--model`.

| File | Bytes |
| --- | ---: |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 54,817,524,224 |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` | 28,800,138,432 |

For vision, put `mmproj-Qwen3.8-Flash-Next-BF16.gguf` beside the shards
before creating the profile. The server also needs the vision executable.

The draft layer comes separately. Pass one of these to `--mtp`.

- A ready runtime directory with `experts.bin`, `dense.bin` and `dense.txt`.
  Preparation links these files and supplies the bundled draft vocabulary.
- A Q2_0 MTP GGUF produced by `mtp_pack.py`.
- A directory with `mtp-manifest.json` and its 31 BF16 tensor files from
  `Qwen/Qwen3.8-Flash-Next` revision `de4b8e4d43b917e7706784d8bb445c9af86a3540`.
  Preparation verifies the tensor hashes and builds the Q2_0 draft layer.

Allow about 54 GB of free space for the pack and draft layer. The default
output is `models/iq3_s`, with `pack/`, `mtp/rt/` and `server.json` inside.
Keep the GGUF shards and any linked runtime files in place. Preparation
checks their sizes without hashing the full model.

Repeat the command to resume an interrupted expert pack. It keeps an existing
profile and reuses finished files. Use a fresh `--out` directory when
changing inputs.
