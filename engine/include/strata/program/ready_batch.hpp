#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::program {

// Like vLLM's dynamic speculative schedule, choose before the next draws.
// Count live decoders across pipeline stages. Keep the configured threshold
// while a slot reads a prompt. Four and eight streams gained on three 3090s.
template<class Slots>
bool busy_mtp_decode(const Slots& slots) {
    int live = 0;
    for (const auto& s : slots) {
        if (!s.active || s.stop) continue;
        if (s.rd_on) return false;
        ++live;
    }
    return live >= 4;
}

inline float mtp_min_p(float base, bool request_set, bool busy_sampled) {
    return busy_sampled && !request_set && base > 0 && base < 1 ? 1.0f : base;
}

// vLLM V1 running queue: spend the remaining token budget in request order.
// A slot belongs to one outstanding forward pass until its verdict.
class ReadyBatch {
    std::vector<int64_t> issued;
    std::vector<unsigned char> busy;
    int cursor = 0;
public:
    explicit ReadyBatch(int slots) : issued(slots, -1), busy(slots) {}
    struct Request { int slot, rows; };
    static constexpr int defer = -2;  // ready, but needs a fresh row budget
    bool available(int slot) const { return !busy[slot]; }
    void complete(const int* rows, int n) {
        for (int i=0; i<n; ++i) busy[rows[i]] = 0;
    }
    template<class Width>
    int plan(Request* out, int budget, int64_t tick, int64_t cutoff, Width width) {
        int count = 0, first_deferred = -1;
        const int n = (int)busy.size();
        for (int i = 0; i < n && budget > 0; ++i) {
            const int b = (cursor + i) % n;
            if (busy[b] || issued[b] > cutoff) continue;
            const int w = width(b, budget);
            if (w == defer) {
                if (first_deferred < 0) first_deferred = b;
                continue;
            }
            if (w < 0) return -1;
            if (!w) continue;
            // Prompt rows and deterministic drafts can fill a partial pass.
            const int take = std::min(w, budget);
            out[count++] = {b, take};
            budget -= take;
        }
        for (int i = 0; i < count; ++i) {
            busy[out[i].slot] = 1;
            issued[out[i].slot] = tick;
        }
        // Smaller requests may fill a gap without starving the one that waited.
        if (first_deferred >= 0) cursor = first_deferred;
        else if (count) cursor = (out[count-1].slot+1) % n;
        return count;
    }
};
} // namespace strata::program
