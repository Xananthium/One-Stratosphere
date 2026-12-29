// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Modified from tests/v1/spec_decode/test_acceptance_estimator.py
// (vLLM cfafcf14164b6e54868c8fe9164c90e72509705d) for the CPU fit API.
#include "strata/spec/acceptance_estimator.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <type_traits>

using strata::spec::AcceptanceFit;
using strata::spec::OnlineAcceptanceEstimator;
static_assert(std::is_trivially_copyable_v<AcceptanceFit>);
static_assert(AcceptanceFit::max_steps == 8 && AcceptanceFit::max_log_odds == 40.0f);
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

static void finish_round(OnlineAcceptanceEstimator& estimator) {
    for (int i = 0; i < 100; ++i) estimator.step();
}

static float sigmoid(float logit) {
    return 1.0f / (1.0f + std::exp(-logit));
}

int main() {
    {
        OnlineAcceptanceEstimator estimator;
        const auto& fit = estimator.fit();
        CHECK(fit.slope == 0.5f);
        for (float b : fit.bias) CHECK(b == -0.2f);

        // Only five labels. Position 2 is unreachable after a rejection in
        // the first request and trimmed before verification in the second.
        const float f0[] = {1, 3, 10}, p0[] = {0.5f, 0.25f, 0.75f};
        const float f1[] = {4, -5, -8}, p1[] = {0.5f, 0.5f, 0.25f};
        const float f2[] = {-6}, p2[] = {0.5f};
        estimator.observe(f0, p0, 3, 1);
        estimator.observe(f1, p1, 2, 2);
        estimator.observe(nullptr, nullptr, 0, 0);
        for (int i = 0; i < 99; ++i) CHECK(!estimator.step());
        CHECK(fit.slope == 0.5f && fit.bias[0] == -0.2f);
        estimator.observe(f2, p2, 1, 0);
        CHECK(estimator.step());

        // Independent fp64 dense solve. Rows of the augmented matrix are
        // [21.1885, -0.25, -0.6875 | 2.25], [-0.25, 0.751, 0 | 0.5],
        // [-0.6875, 0, 0.4385 | 0.25]. Damp the slope by 5/55, substitute
        // it into the last two rows and damp their solutions by 3/53 and 2/52.
        CHECK(std::abs(fit.slope - 0.512748027) < 1e-6);
        CHECK(std::abs(fit.bias[0] + 0.162074190) < 1e-6);
        CHECK(std::abs(fit.bias[1] + 0.177303371) < 1e-6);
        for (int k = 2; k < 8; ++k) CHECK(fit.bias[k] == -0.2f);

        // A new round starts with empty statistics and keeps the learned fit.
        const auto previous = fit;
        finish_round(estimator);
        CHECK(fit.slope == previous.slope);
        for (int k = 0; k < 8; ++k) CHECK(fit.bias[k] == previous.bias[k]);
    }
    {
        OnlineAcceptanceEstimator estimator;
        const float f[] = {0, NAN, 0, 0, 0, 0, 0, 0};
        const float p[] = {0.5f, 0, 0.5f, NAN, -0.1f, 1.1f, INFINITY, 0.5f};
        estimator.observe(f, p, 8, 7);
        finish_round(estimator);
        const auto& fit = estimator.fit();
        CHECK(fit.slope == 0.5f);
        const double delta = 0.5 / 0.251 / 51;
        CHECK(std::abs(fit.bias[0] + 0.2 - delta) < 1e-6);
        CHECK(fit.bias[2] == fit.bias[0]);
        CHECK(std::abs(fit.bias[7] + 0.2 + delta) < 1e-6);
        for (int k : {1, 3, 4, 5, 6}) CHECK(fit.bias[k] == -0.2f);
    }
    {
        OnlineAcceptanceEstimator estimator;
        const float high = 100, low = -100, p = 0.5f;
        estimator.observe(&high, &p, 1, 1);
        estimator.observe(&low, &p, 1, 0);
        finish_round(estimator);
        CHECK(std::abs(estimator.fit().slope - (0.5 + 40 / 800.001 * 2 / 52)) < 1e-6);
    }
    {
        // Ridge disappears in fp32 at 2^16. A saturated extra rejection
        // changes only the bias gradient, giving an infinite slope step.
        OnlineAcceptanceEstimator estimator;
        const float one = 1, zero = 0, half = 0.5f;
        for (int i = 0; i < (1 << 18); ++i) estimator.observe(&one, &half, 1, 1);
        estimator.observe(&zero, &one, 1, 0);
        finish_round(estimator);
        CHECK(estimator.fit().slope == 0.5f);
        CHECK(std::abs(estimator.fit().bias[0] - 1.8f) < 1e-3f);
    }
    {
        // Predictions of one have zero curvature. Repeated rejections must
        // respect the logit budget and never reverse the sign of the slope.
        OnlineAcceptanceEstimator estimator;
        const float f = 40, p = 1;
        for (int round = 0; round < 24; ++round) {
            const auto before = estimator.fit();
            estimator.observe(&f, &p, 1, 0);
            finish_round(estimator);
            const auto& fit = estimator.fit();
            CHECK(fit.slope >= 0);
            CHECK(40 * std::abs(fit.slope - before.slope) + std::abs(fit.bias[0] - before.bias[0]) <= 2.00001f);
            if (round == 0) CHECK(fit.slope == 0.475f && fit.bias[0] == -1.2f);
        }
    }
    {
        // Recover a known logistic model from prefix-censored observations.
        OnlineAcceptanceEstimator estimator;
        std::mt19937 rng(0);
        std::uniform_real_distribution<float> uniform(0, 1);
        const float bias[] = {1.4f, 0.9f, 0.4f, -0.1f};
        const auto& fit = estimator.fit();
        for (int batch = 0; batch < 1200; ++batch) {
            for (int slot = 0; slot < 32; ++slot) {
                float f[4], p[4];
                int accepted = 0;
                for (int k = 0; k < 4; ++k) {
                    f[k] = 8 * uniform(rng);
                    p[k] = sigmoid(fit.slope * f[k] + fit.bias[k]);
                    if (uniform(rng) >= sigmoid(0.6f * f[k] + bias[k])) break;
                    ++accepted;
                }
                estimator.observe(f, p, 4, accepted);
            }
            CHECK(estimator.step() == ((batch + 1) % 100 == 0));
        }
        CHECK(std::abs(fit.slope - 0.6f) < 0.1f);
        for (int k = 0; k < 4; ++k) CHECK(std::abs(fit.bias[k] - bias[k]) < 0.3f);
    }
    return 0;
}
