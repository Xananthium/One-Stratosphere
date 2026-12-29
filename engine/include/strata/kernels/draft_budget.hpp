// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from vllm/v1/worker/gpu/spec_decode/{draft_early_exit,acceptance_estimator}.py
// at cfafcf14164b6e54868c8fe9164c90e72509705d. Carry the fit and running
// survival probabilities in each CUDA graph's existing row storage.
#pragma once

#include "strata/spec/acceptance_estimator.hpp"

namespace strata::kernels {

struct DraftBudget {
    int budget = -1;  // negative disables adaptive stopping for this slot
    float threshold = 0;
    spec::AcceptanceFit fit;
    float row_price = 0;  // minimum gain to pay for a verifier row
};

struct DraftProgress {
    DraftBudget plan;
    // Updated only by executed sampler steps. Position zero starts a new
    // prefix on every replay, so an earlier chain's tail is never read.
    int drafted;
    float confidence;
    float survival[spec::AcceptanceFit::max_steps];
};

}  // namespace strata::kernels
