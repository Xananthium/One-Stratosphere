# Working on One Stratosphere

- Follow [CONTRIBUTING.md](CONTRIBUTING.md). AI-assisted changes need regression tests.
- Start at `one-stratosphere` for the public commands and `terminal/tools/one_profile.py` for the three-card profile. Keep one source of truth for each setting. Report incompatible explicit choices before starting an engine.
- Trace requests through `terminal/serve/server.py`, `engine/src/program/generate.cpp` and the controllers under `engine/include/strata/`. Keep per-request sampling, cancellation, image positions and partial draft commits independent.
- Preserve the native engine protocol and existing profile files. Keep private requests, API keys, model weights, learned routes and local machine paths out of the repository.

## Verification

Run `./tools/check` with the Python environment active. For queue changes run
`python tools/check_concurrent.py` with PDD Kit and update the corresponding
controller tests. When resuming a PDD Kit session, read
`pdd-kit tool progress show --format json` and keep its verification record current.

For CUDA changes, build for the target architecture and compare numerical
outputs against a reference. For throughput changes use the
[benchmark workloads](docs/benchmarks.md#repeat-the-runs). Report hardware,
cache reuse and client latency with aggregate throughput. Keep hardware
measurements distinct from bounded checks and formal proofs.
