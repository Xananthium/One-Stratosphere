// Host-side indices for a verify/decode window. Each pass borrows the dispatch's
// expert-to-index table (initially all -1) and clears only the entries it touched.
#pragma once

#include "strata/kernels/verify_kernels.hpp"

#include <cstdint>
#include <vector>

namespace strata::core {

inline constexpr int kMaxWindowEntries = strata::kernels::kWindowMaxT <= 8 ? 128 : 256;
static_assert(strata::kernels::kWindowMaxT * 10 <= kMaxWindowEntries);

// One ID per actual route, including duplicate experts and proposals later
// rejected. Check the complete stage before changing either counter. A missing
// GPU pointer or malformed expert ID is recorded as UINT16_MAX by the plan.
// Only callers tracking skipped entries can omit routed work in layers 0..47.
inline bool fold_gpu_routes(const uint16_t* ids, int first, int end, int entries, int experts,
                            std::vector<float>& usage, std::vector<uint64_t>& routes,
                            int* skipped_entries = nullptr) {
    int omitted = 0;
    for (int l = first; l < end; ++l) {
        for (int i = 0; i < entries; ++i) {
            const auto id = ids[(l - first) * entries + i];
            if (id == strata::kernels::kSkippedGpuRoute) {
                if (!skipped_entries || l < 0 || l > 47) return false;
                ++omitted;
            } else if (id >= experts || id == UINT16_MAX) return false;
        }
    }
    if (skipped_entries) *skipped_entries = omitted;
    if (usage.empty()) return true;
    for (int l = first; l < end; ++l) {
        const int base = l * experts;
        for (int i = 0; i < entries; ++i) {
            const auto id = *ids++;
            if (id == strata::kernels::kSkippedGpuRoute) continue;
            const int j = base + id;
            usage[j] += 1.0f;   // round each occurrence as the CPU dispatcher does
            if (!routes.empty()) ++routes[j];
        }
    }
    return true;
}

// Groups follow first occurrence. The chain from first[q] preserves routing
// order within a group, even when the PCIe groups are emitted after VRAM.
struct WindowRoutes {
    int count = 0;
    int16_t first[kMaxWindowEntries], next[kMaxWindowEntries];
    int16_t min_rank[kMaxWindowEntries], rows[kMaxWindowEntries];
    int16_t token[kMaxWindowEntries];

    WindowRoutes(const int32_t* ids, int n_tok, int k, int64_t n_expert, int16_t* index) {
        int16_t last[kMaxWindowEntries];
        int i = 0;
        for (int t = 0; t < n_tok; ++t) {
            for (int j = 0; j < k; ++j, ++i) {
                const int32_t e = ids[i];
                const bool valid = e >= 0 && e < n_expert;
                int q = valid ? index[e] : -1;
                if (!valid) {
                    // Malformed input still appears in the route dump before the
                    // dispatch reports the first bad entry. Never index by it.
                    for (int a = 0; a < count; ++a)
                        if (ids[first[a]] == e) { q = a; break; }
                }
                if (q < 0) {
                    q = count++;
                    if (valid) index[e] = (int16_t) q;
                    first[q] = (int16_t) i;
                    rows[q] = 1;
                    min_rank[q] = (int16_t) j;
                } else {
                    next[last[q]] = (int16_t) i;
                    ++rows[q];
                    if (j < min_rank[q]) min_rank[q] = (int16_t) j;
                }
                token[i] = (int16_t) t;
                last[q] = (int16_t) i;
            }
        }
        for (int q = 0; q < count; ++q) {
            next[last[q]] = -1;
            const int32_t e = ids[first[q]];
            if (e >= 0 && e < n_expert) index[e] = -1;
        }
    }

    void emit(int i, int32_t* dst, int32_t* tok, int& entries) const {
        for (; i >= 0; i = next[i]) {
            dst[entries] = i;
            tok[entries++] = token[i];
        }
    }
};

// Build only after peer/remote claims. Individual entries of the same expert
// can have different owners. A miss belongs to exactly one cold-read batch.
struct CpuWindowRoutes {
    bool active[strata::kernels::kWindowMaxT] = {};
    bool any = false;
    int count = 0;
    int64_t miss[kMaxWindowEntries];
    int16_t miss_of[kMaxWindowEntries], job[kMaxWindowEntries];

    CpuWindowRoutes(const int32_t* ids, const int32_t* kind, int n_tok, int k, int64_t n_expert, int16_t* index) {
        int i = 0;
        for (int t = 0; t < n_tok; ++t) {
            for (int j = 0; j < k; ++j, ++i) {
                if (kind[i] != -1) continue;
                any = active[t] = true;
                const int32_t e = ids[i];
                if (e < 0 || e >= n_expert) continue;  // reported by the job loop
                if (index[e] < 0) {
                    index[e] = (int16_t) count;
                    job[count] = -1;
                    miss[count++] = e;
                }
                miss_of[i] = index[e];
            }
        }
        for (int q = 0; q < count; ++q) index[miss[q]] = -1;
    }
};

}  // namespace strata::core
