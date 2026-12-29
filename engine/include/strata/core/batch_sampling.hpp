#pragma once

#include "strata/core/coupled_draft.hpp"
#include "strata/kernels/window_limits.hpp"

#include <vector>

namespace strata::core {

// One pinned upload per window, irrespective of slot count. A contiguous slot
// block needs its tail only once. Each following row slides over that tail
// and the inputs up to (and including) the row being verified.
struct BatchSampling {
    strata::kernels::BatchSampleRow row[strata::kernels::kWindowMaxT];
    int32_t history[strata::kernels::kWindowMaxT * kCoupledHistCap];

    size_t pack(const int* slots, int n, const int32_t* tokens, const int64_t* pos,
                const int32_t* const* q, const std::vector<strata::kernels::SamplerParams>& params,
                const std::vector<std::vector<int32_t>>& tails, int32_t* device_history) {
        int used = 0;
        for (int t = 0; t < n;) {
            const int b = slots[t];
            auto p = params[b];
            const int h = p.penalty_repeat != 1 || p.penalty_freq != 0 || p.penalty_present != 0
                ? coupled_hist_len(p.penalty_last_n, kCoupledHistCap) : 0;
            const int start = used;
            if (h) {
                const auto& tail = tails[b];
                const int take = std::min(h - 1, (int) tail.size());
                std::copy(tail.end() - take, tail.end(), history + used);
                used += take;
            }
            do {
                p.counter = (uint64_t) pos[t];
                if (h) history[used++] = tokens[t];
                p.penalty_last_n = std::min(h, used - start);
                const auto* proposal = q && t + 1 < n && slots[t+1] == b ? q[t] : nullptr;
                row[t] = {p, h ? device_history + used - p.penalty_last_n : nullptr,
                          proposal, proposal ? tokens[t+1] : -1};
            } while (++t < n && slots[t] == b);
        }
        return used ? sizeof(row) + used * sizeof(int32_t) : n * sizeof(row[0]);
    }
};

}  // namespace strata::core
