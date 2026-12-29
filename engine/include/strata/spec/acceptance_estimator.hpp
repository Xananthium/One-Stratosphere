// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Modified from vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py
// (vLLM cfafcf14164b6e54868c8fe9164c90e72509705d). Accumulate and refit
// on the CPU from the draft-time features and predictions of each slot.
#pragma once

#include "strata/spec/controller.hpp"
#include <algorithm>
#include <cmath>

namespace strata::spec {

// At draft time, position k predicts conditional acceptance as
// sigmoid(slope * logit(max q) + bias[k]).
struct AcceptanceFit {
    static constexpr int max_steps = K_MAX;
    static constexpr float max_log_odds = 40.0f;
    float slope = 0.5f;
    float bias[max_steps] = {-0.2f, -0.2f, -0.2f, -0.2f, -0.2f, -0.2f, -0.2f, -0.2f};
};

class OnlineAcceptanceEstimator {
public:
    const AcceptanceFit& fit() const { return fit_; }

    // Counts exclude the bonus token. Verification labels the accepted prefix
    // and the first rejection only. Trimmed and unreachable positions have no label.
    void observe(const float* features, const float* predictions, int offered, int accepted) {
        for (int k = 0; k < std::min(offered, AcceptanceFit::max_steps) && k <= accepted; ++k) {
            const float p = predictions[k];
            if (!std::isfinite(features[k]) || !(p >= 0.0f && p <= 1.0f)) continue;
            const float f = std::clamp(features[k], -AcceptanceFit::max_log_odds, AcceptanceFit::max_log_odds);
            const float w = p * (1.0f - p);
            const float residual = (k < accepted ? 1.0f : 0.0f) - p;
            auto& s = stats_[k];
            s.a += w * f * f;
            s.b += w * f;
            s.c += w;
            s.g0 += residual * f;
            s.g1 += residual;
            s.n += 1.0f;
        }
    }

    // Once per scored batch, after all its slots have been observed.
    bool step() {
        if (++steps_since_refit_ < refit_interval) return false;
        steps_since_refit_ = 0;
        refit();
        return true;
    }

private:
    static constexpr int refit_interval = 100;
    static constexpr float damping_observations = 50.0f;
    static constexpr float l2 = 1e-3f;
    static constexpr float max_logit_step = 2.0f;

    // Per-position IRLS contributions for design row [feature, e_k].
    struct Stats {
        float a, b, c;  // X^T W X
        float g0, g1;   // X^T (Y - P)
        float n;
    };
    Stats stats_[AcceptanceFit::max_steps]{};
    AcceptanceFit fit_;
    int steps_since_refit_ = 0;

    static float damp_and_bound(float delta, float n, float limit) {
        delta *= n / (n + damping_observations);
        // A singular solve can give infinity. Discard it before clamping.
        return std::isfinite(delta) ? std::clamp(delta, -limit, limit) : 0.0f;
    }

    void refit() {
        // Eliminate the diagonal intercept block from the ridge-regularized
        // Newton equations to solve for the shared slope.
        float a = 0, g0 = 0, shrink = 0, coupling = 0, total_n = 0;
        for (const auto& s : stats_) {
            const float c = s.c + l2;
            a += s.a;
            g0 += s.g0;
            shrink += s.b * s.b / c;
            coupling += s.b * s.g1 / c;
            total_n += s.n;
        }
        constexpr float max_step_w = max_logit_step / 2.0f / AcceptanceFit::max_log_odds;
        float step_w = damp_and_bound((g0 - coupling) / (a + l2 - shrink), total_n, max_step_w);
        if (fit_.slope + step_w < 0.0f) step_w = 0.0f;
        fit_.slope += step_w;

        // Back-substitute the actual slope update. Each intercept can spend
        // the remainder of the logit budget, damped by its own sample count.
        const float max_step_bias = max_logit_step - std::abs(step_w) * AcceptanceFit::max_log_odds;
        for (int k = 0; k < AcceptanceFit::max_steps; ++k) {
            auto& s = stats_[k];
            const float delta = (s.g1 - s.b * step_w) / (s.c + l2);
            fit_.bias[k] += damp_and_bound(delta, s.n, max_step_bias);
            s = {};
        }
    }
};

}  // namespace strata::spec
