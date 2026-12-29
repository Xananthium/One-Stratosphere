# Source acknowledgements

[One Stratosphere](../README.md) includes work by the contributors to
[vLLM](https://github.com/vllm-project/vllm/tree/cfafcf14164b6e54868c8fe9164c90e72509705d),
distributed under the [Apache License 2.0](Apache-2.0.txt).

The native MTP implementation adapts these files from that revision.

| vLLM source | One Stratosphere changes |
| --- | --- |
| [acceptance_estimator.py](https://github.com/vllm-project/vllm/blob/cfafcf14164b6e54868c8fe9164c90e72509705d/vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py) | Fit on the host with probabilities captured at proposal time. Compute the feature during the CUDA sampler's top-k merge. |
| [adaptive_verification.py](https://github.com/vllm-project/vllm/blob/cfafcf14164b6e54868c8fe9164c90e72509705d/vllm/v1/worker/gpu/spec_decode/adaptive_verification.py) | Price exact-width replays across pipeline stages. Rank draft prefixes before launch and freeze each extra row's cost for the current proposal. |
| [draft_early_exit.py](https://github.com/vllm-project/vllm/blob/cfafcf14164b6e54868c8fe9164c90e72509705d/vllm/v1/worker/gpu/spec_decode/draft_early_exit.py) | Evaluate stopping decisions inside the existing singleton and batched CUDA graphs. |
| [Speculative decoding tests](https://github.com/vllm-project/vllm/tree/cfafcf14164b6e54868c8fe9164c90e72509705d/tests/v1/spec_decode) | Port numerical and budget fixtures to C++ and exercise CUDA graph replay. |

The project's original code remains under its [MIT license](../LICENSE).
