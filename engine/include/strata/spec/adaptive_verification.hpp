// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from vllm/v1/worker/gpu/spec_decode/adaptive_verification.py
// at cfafcf14164b6e54868c8fe9164c90e72509705d. The host owns several
// asynchronous pipeline stages and the verifier captures each actual width.
#pragma once

#include "strata/spec/acceptance_estimator.hpp"
#include "strata/kernels/window_limits.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace strata::spec {

struct ConfidenceHistory {
    struct Mean {
        double sum = 0, count = 0;
        void add(double p, double limit) {
            sum += p;
            if (++count > limit) {
                sum *= limit / count;
                count = limit;
            }
        }
    };
    Mean at[K_MAX];
};

// A slot starts optimistically, then uses its last proposal. Fill any
// positions skipped by early exit with the running, population-shrunk mean.
struct AdaptiveSlot {
    ConfidenceHistory history;
    float predictions[K_MAX]{};
    int drafted = -1;
    AcceptanceFit fit;
    float row_price = 0;
    bool adaptive = false;

    double forecast(int j, const ConfidenceHistory& population) const {
        if (drafted < 0) return 1;
        if (j < drafted) return predictions[j];
        const auto& all = population.at[j];
        const auto& own = history.at[j];
        const double prior = (all.sum + .5) / (all.count + 1.);
        return (own.sum + 20. * prior) / (own.count + 20.);
    }

    // Each confidence is the conditional probability of accepting this
    // position given the prefix. A draw may change later features, never its
    // own admission. A skipped position contributes no estimator labels.
    int collect(const float* features, int count, ConfidenceHistory& population) {
        drafted = count;
        int take = 0;
        float survival = 1;
        for (int j = 0; j < count; ++j) {
            const float f = features[j];
            const float p = std::isfinite(f) ? 1.f / (1.f + std::exp(-(fit.slope * f + fit.bias[j]))) : 0.f;
            predictions[j] = p;
            history.at[j].add(p, 500);
            population.at[j].add(p, 10000);
            survival *= p;
            if (survival > row_price) ++take;
        }
        return take;
    }
};

struct DraftCosts {
    double fixed_ms, row_ms, draft_step_ms;
};

// Three-3090 seed from measured exact-width replay and native MTP graphs.
// Update the dense curve from completed first-stage replays, which never
// include the draft head. Factor out context traffic before fitting rows.
class PipelineCosts {
    static constexpr double kv_ms = 1.23e-6;  // per stage and cached token
    double base_ms = 2.45, row_ms = .635;
    struct Sample { int rows; double ms; };
    std::array<Sample, 64> samples;
    size_t next = 0;
public:
    void observe(int rows, int64_t kv, double ms) {
        samples[next++] = {rows, ms - kv * kv_ms};
        if (next != samples.size()) return;
        next = 0;
        // Aggregate medians by exact width before the affine fit. A single
        // delayed host poll mustn't price out a graph for a whole request.
        std::sort(samples.begin(), samples.end(), [](Sample a, Sample b) {
            return a.rows == b.rows ? a.ms < b.ms : a.rows < b.rows;
        });
        double x = 0, y = 0, xx = 0, xy = 0, n = 0;
        for (size_t i = 0, last; i < samples.size(); i = last) {
            const int r = samples[i].rows;
            for (last = i + 1; last < samples.size() && samples[last].rows == r; ++last) {}
            const double median = .5 * (samples[(i + last - 1) / 2].ms + samples[(i + last) / 2].ms);
            x += r; y += median; xx += r * r; xy += r * median; ++n;
        }
        const double det = n * xx - x * x;
        if (det == 0) return;
        const double slope = (n * xy - x * y) / det;
        const double base = (y - slope * x) / n;
        if (base > 0 && slope >= 0) {
            row_ms += .125 * (slope - row_ms);
            base_ms += .125 * (base - base_ms);
        }
    }

    DraftCosts price(int requests, int live, int stages, int64_t kv, int tile_width) const {
        // Charge the sum of stages for a lone window. As the pipe fills,
        // charge only its bottleneck. Drafting shares the final GPU.
        const double share = double(requests) / std::max(live, requests);
        const double stages_paid = std::max(1., stages * share);
        constexpr double step[] = {0, .690, 1.020, 1.186, 1.257};
        double draft = 0;
        for (int n = requests; n > 0;) {
            const int w = std::min(n, std::clamp(tile_width, 1, 4));
            draft += step[w];
            n -= w;
        }
        // Native draft attention retains a 32K ring on this profile.
        draft += .10 * std::min(double(requests), double(kv) / 32768.);
        return {(base_ms + kv_ms * kv) * stages_paid, row_ms * stages_paid,
                draft * std::max(share, .75)};
    }
};

struct DraftPlan {
    int budget = 0;
    float stop = 0, row_price = 0;
    int quota[kernels::kWindowMaxT]{};
    int capacity[kernels::kWindowMaxT]{};
};

// vLLM get_num_tokens and assign_draft_token_budget. Rank cumulative
// probabilities globally with stable request-major ties. One controller
// prices the whole verdict before any of its next samples are drawn.
class AdaptiveVerification {
    struct Candidate { double survival; int request, depth; };
    static constexpr int max_rows = kernels::kWindowMaxT;
    Candidate scores[max_rows * K_MAX];
    int size = 0;
public:
    void add(int request, const AdaptiveSlot& slot, int capacity, const ConfidenceHistory& population) {
        double survival = 1;
        for (int j = 0; j < capacity; ++j) {
            survival *= slot.forecast(j, population);
            scores[size++] = {survival, request, j + 1};
        }
    }

    DraftPlan plan(int requests, int max_depth, int rows, DraftCosts cost) {
        std::sort(scores, scores + size, [](Candidate a, Candidate b) {
            if (a.survival != b.survival) return a.survival > b.survival;
            return a.request == b.request ? a.depth < b.depth : a.request < b.request;
        });
        const int limit = std::min(size, rows - requests);
        // One draft step is already needed to catch up the MTP ring.
        // Extra steps cost time only when the tile reaches that depth.
        // Optimize vLLM's acceptance/time ratio at every possible depth.
        DraftPlan result;
        int horizon = 1;
        double best = requests / (cost.fixed_ms + requests * cost.row_ms + cost.draft_step_ms);
        for (int h = cost.draft_step_ms > 0 ? 1 : max_depth; h <= max_depth; ++h) {
            double expected = requests;
            const double fixed = cost.fixed_ms + cost.draft_step_ms * h;
            for (int i = 0, k = 0; i < size && k < limit; ++i) {
                if (scores[i].depth > h) continue;
                expected += scores[i].survival;
                ++k;
                const double rate = expected / (fixed + (requests + k) * cost.row_ms);
                if (rate > best) {
                    best = rate;
                    horizon = h;
                    result.budget = k;
                }
            }
        }
        // Refill any unused physical capacity. A cheap previous step can
        // predict a small budget, yet the next token may be almost certain.
        // The graph rechecks the price against those fresh confidences.
        for (int i = 0, k = 0; i < size; ++i) {
            const auto& score = scores[i];
            if (score.depth <= horizon && k < result.budget) {
                ++result.quota[score.request];
                ++k;
            }
        }
        std::copy_n(result.quota, max_rows, result.capacity);
        for (int i = 0, spare = limit - result.budget; spare && i < size; ++i) {
            const auto& score = scores[i];
            if (score.depth > result.capacity[score.request]) {
                ++result.capacity[score.request];
                --spare;
            }
        }
        result.stop = float(best * cost.draft_step_ms);
        // For affine costs the next draft pays iff its survival exceeds
        // best * row_ms. Freeze this price across the asynchronous launch.
        // Unlike a second global sort after a shared early exit, this can't
        // drop an earlier sample because another lane drafted one more row.
        // ReadyBatch still enforces the physical row limit on whole chains.
        result.row_price = float(best * cost.row_ms);
        return result;
    }
};

}  // namespace strata::spec
