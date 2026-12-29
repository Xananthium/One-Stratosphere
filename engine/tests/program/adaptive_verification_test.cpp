// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from tests/v1/spec_decode/test_adaptive_verification.py at
// cfafcf14164b6e54868c8fe9164c90e72509705d for exact-width pipeline replays.
// Includes an independent exhaustive check of each sampled optimization.
#include "strata/spec/adaptive_verification.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

using namespace strata::spec;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

static float feature(double p) { return float(2. * (std::log(p / (1. - p)) + .2)); }
static bool near(double x, double y) { return std::abs(x - y) < 1.e-6; }

int main() {
    ConfidenceHistory population;
    AdaptiveSlot a, b;
    CHECK(a.forecast(0, population) == 1);
    const float f[] = {feature(.8), feature(.6), feature(.4)};
    const float g[] = {feature(.2), feature(.9), feature(.7)};
    CHECK(a.collect(f, 2, population) == 2 && b.collect(g, 3, population) == 3);
    a.drafted = 0;
    CHECK(near(a.forecast(0, population), (.8 + 20 * .5) / 21));
    CHECK(near(a.forecast(1, population), (.6 + 20 * (2. / 3)) / 21));
    CHECK(near(a.forecast(2, population), .6));
    a = {};
    a.drafted = 0;
    CHECK(near(a.forecast(1, population), 2. / 3));
    for (int i = 0; i < 12000; ++i) a.collect(f, 2, population);
    CHECK(a.history.at[1].count == 500 && population.at[0].count == 10000);

    {   // The budget binds at one. The high-confidence slot is second.
        AdaptiveSlot weak, strong;
        weak.drafted = strong.drafted = 2;
        weak.predictions[0] = weak.predictions[1] = .1f;
        strong.predictions[0] = strong.predictions[1] = .9f;
        AdaptiveVerification batch;
        batch.add(0, weak, 2, population);
        batch.add(1, strong, 2, population);
        const auto p = batch.plan(2, 2, 3, {1, 0, .3});
        CHECK(p.budget == 1 && p.quota[0] == 0 && p.quota[1] == 1);
        CHECK(near(p.stop, .3 * 2.9 / 1.3));
    }
    {   // Skipped future positions are estimated and can recover.
        AdaptiveSlot slot;
        slot.drafted = 1;
        slot.predictions[0] = .9f;
        AdaptiveVerification batch;
        batch.add(0, slot, 2, {});
        batch.add(1, slot, 2, {});
        const auto p = batch.plan(2, 2, 6, {1, 0, 0});
        CHECK(p.budget == 4);
    }
    {   // Equal marginal value keeps the shorter pass. Tied survivals
        // spend a scarce row in request-major, then prefix order.
        AdaptiveSlot slot;
        slot.drafted = 1;
        slot.predictions[0] = .5f;
        AdaptiveVerification batch;
        batch.add(0, slot, 1, population);
        CHECK(batch.plan(1, 1, 2, {1, 1, 0}).budget == 0);
        AdaptiveVerification tie;
        tie.add(0, {}, 3, {});
        tie.add(1, {}, 3, {});
        const auto p = tie.plan(2, 3, 6, {1, 0, 0});
        CHECK(p.quota[0] == 3 && p.quota[1] == 1);
    }
    {   // Two possible first-token draws yield different later logits
        // and a shared exit at different depths. Neither may evict draft 0.
        const float left[] = {feature(.3), feature(.1)};
        const float right[] = {feature(.3), feature(.9), feature(.8)};
        a = {}; b = {};
        a.row_price = b.row_price = .25f;
        CHECK(a.collect(left, 2, population) == 1);
        CHECK(b.collect(right, 3, population) == 2);
        const float bad[] = {feature(.99), std::numeric_limits<float>::quiet_NaN(), feature(.99)};
        CHECK(a.collect(bad, 3, population) == 1);
        CHECK(a.predictions[1] == 0);
        // Slot state keeps the launch-time fit when a different batch refits.
        OnlineAcceptanceEstimator est;
        for (int i = 0; i < 100; ++i) {
            est.observe(left, a.predictions, 1, 0);
            est.step();
        }
        CHECK(est.fit().bias[0] != a.fit.bias[0]);
        CHECK(a.collect(right, 3, population) == 2);
        CHECK(near(a.predictions[0], .3));
    }
    {   // A delayed poll among repeated times mustn't dominate a price.
        PipelineCosts model, reference;
        for (int j = 0; j < 64; ++j) {
            int n = 1 + (j & 3);
            double ms = 2. + n;
            model.observe(n, 0, j == 2 ? 2000 : ms);
            reference.observe(n, 0, ms);
        }
        const auto solo = model.price(1, 1, 3, 0, 4);
        const auto parallel = model.price(1, 8, 3, 0, 4);
        CHECK(near(solo.row_ms, reference.price(1, 1, 3, 0, 4).row_ms));
        CHECK(near(solo.row_ms, 3 * parallel.row_ms));
        CHECK(model.price(2, 8, 3, 196322, 4).fixed_ms > parallel.fixed_ms);
        CHECK(model.price(5, 8, 3, 0, 4).draft_step_ms > parallel.draft_step_ms);
    }

    {   // A weak prior can give a slot zero predicted drafts. A new
        // high-confidence prefix can still borrow unused physical rows.
        AdaptiveSlot slot;
        slot.drafted = 5;
        AdaptiveVerification batch;
        batch.add(0, slot, 5, {});
        const auto p = batch.plan(1, 5, 16, {4, .7, .8});
        CHECK(p.budget == 0 && p.capacity[0] == 5);
        float high[5] = {8, 8, 8, 8, 8};
        slot.row_price = p.row_price;
        CHECK(slot.collect(high, 5, population) == 5);
        AdaptiveVerification next;
        next.add(0, slot, 5, population);
        CHECK(next.plan(1, 5, 16, {4, .7, .8}).budget == 5);
    }

    // A separate oracle enumerates every legal per-request prefix and all
    // row limits. This covers ties, zero interest and unequal capacities.
    std::mt19937 rng(2701);
    for (int trial = 0; trial < 20000; ++trial) {
        int n = 1 + rng() % 4, rows = n + rng() % (17 - n);
        DraftCosts c{(1 + rng() % 16) / 4., (rng() % 8) / 8., (rng() % 16) / 8.};
        AdaptiveVerification batch;
        double value[4][4]{};
        int cap[4];
        for (int i = 0; i < n; ++i) {
            AdaptiveSlot slot;
            cap[i] = slot.drafted = rng() % 4;
            double survival = 1;
            for (int j = 0; j < cap[i]; ++j) {
                slot.predictions[j] = (rng() % 9) / 8.f;
                survival *= slot.predictions[j];
                value[i][j + 1] = value[i][j] + survival;
            }
            batch.add(i, slot, cap[i], population);
        }
        const auto p = batch.plan(n, 3, rows, c);
        auto rate = [&](int k, int h, double expected) {
            return expected / (c.fixed_ms + h * c.draft_step_ms + (k + n) * c.row_ms);
        };
        double best = 0;
        auto visit = [&](auto&& self, int i, int k, int h, double expected) -> void {
            if (i == n) { best = std::max(best, rate(k, h, expected)); return; }
            for (int j = 0; j <= cap[i] && n + k + j <= rows; ++j)
                self(self, i + 1, k + j, std::max(h, j), expected + value[i][j]);
        };
        visit(visit, 0, 0, 1, n);
        double expected = n;
        int used = 0, horizon = 1, total = 0, room = 0;
        for (int i = 0; i < n; ++i) {
            CHECK(p.quota[i] >= 0 && p.quota[i] <= cap[i]);
            CHECK(p.capacity[i] >= p.quota[i] && p.capacity[i] <= cap[i]);
            total += cap[i];
            room += p.capacity[i];
            used += p.quota[i];
            horizon = std::max(horizon, p.quota[i]);
            expected += value[i][p.quota[i]];
        }
        CHECK(used == p.budget && used + n <= rows);
        CHECK(room == std::min(rows - n, total));
        CHECK(near(rate(used, horizon, expected), best));
        CHECK(near(p.row_price, best * c.row_ms));
    }
    std::puts("adaptive verification: vLLM fixtures and 20000 exhaustive prefix comparisons passed");
}
