# Contributing to One Stratosphere

Pull requests are welcome. **AI-assisted contributions are welcome with
regression tests.** Read the patch, run the tests and explain the result
in your own words. You are responsible for the code you submit.

## Start here

1. Branch from `main`. Pick one change that users can observe.
2. Add a test that reproduces the bug or exercises the new behavior.
   For a fix, show the failing case before the change and the passing case after it.
3. Run the checks and include the commands and results in your pull request.
   For documentation, check the links and run any changed examples.

With a Python virtual environment active, CMake, Ninja and a C++20 compiler installed,
run the CPU and simulated-engine checks from the repository root.

```sh
python -m pip install -r terminal/requirements.txt
./tools/check
```

| Working on | Start with |
| --- | --- |
| Prompt scheduling | [Prefill steps](engine/tests/program/prefill_step_test.cpp) |
| Adaptive drafting | [Prefix budgets](engine/tests/program/adaptive_verification_test.cpp) and [acceptance estimates](engine/tests/program/acceptance_estimator_test.cpp) |
| GPU memory | [Slot allocation](engine/tests/program/slot_kv_plan_test.cpp) |
| Text and image requests | [Continuous queue tests](terminal/serve/test_continuous_queue.py) |
| Stream limits | [Server settings](terminal/serve/test_parallel.py) |
| Local model setup | [Preparation](terminal/tools/test_prepare_qwen.py) |
| Benchmarking | [Streaming client](terminal/tools/test_serve_load.py) |

For scheduler changes, [PDD Kit](https://github.com/githubnext/pdd-kit)
users can also run `python tools/check_concurrent.py` to check the bounded
queue models and replay inputs against the C++ controllers.

## Performance changes

Include the GPU model and count, model and quantization, input length, cache
reuse, output length and client count. Use the [benchmark commands](docs/benchmarks.md#repeat-the-runs)
before and after the change. Report total throughput and time to first token.
For a kernel, include a numerical comparison against the previous implementation.

Use generated prompts or public fixtures. Keep credentials, private conversations,
model weights and local configuration files out of commits and issue reports.
