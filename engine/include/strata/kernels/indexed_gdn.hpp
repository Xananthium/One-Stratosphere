#pragma once
#include "strata/kernels/window_limits.hpp"
#include <cstdint>
#include "strata/kernels/gdn_budget.hpp"

namespace strata::kernels {

// Raw accepted writes since a frozen dense checkpoint. Every head
// gets a trial before the controller can return it to dense updates.
// Entry energy is a bound on the squared Frobenius norm *after* the write.
struct GdnMeasure {
    float beta, norm_k2, norm_v2, rms;
    int live, skipped, audit, overflow, avoided;
};
struct GdnEntry {
    float key[128], value[128];
    float beta, decay, energy, norm_v;
};
struct GdnLog {
    int head;   // 1-based, 0 if fresh, -1 during dense cooldown
    int count;
    float initial;
    int useful; // avoided at least one dense read in this cycle
    GdnEntry entry[48];
};
struct GdnJournal { GdnLog log[48]; };

// Like vLLM's fused_recurrent_gated_delta_rule: one sequence per grid
// slice, with its state chosen by a device index. The state allocations
// here are separate, so the table stores their bases instead of a stride.
struct GdnSlot {
    float* state;
    const int32_t* accepted;
    float* ple = nullptr;
    GdnJournal* journal = nullptr;
};

// vLLM's query_start_loc and expanded request mapping. Store the offsets
// beside the IDs so one transfer stages a window and one saves it for commit.
// Unused slices end at n and return before dereferencing a state pointer.
struct GdnIndex {
    const GdnSlot* table = nullptr;
    const int32_t* slots = nullptr;
    const int32_t* begin = nullptr;  // first token of this token's request
    const int32_t* first = nullptr;  // exclusive scan of request lengths
    const int32_t* hbase = nullptr;  // save base, first input length, second input base
    uint64_t layer = 0;
    int rows = 0;

    static constexpr int words(int n) { return 3*n + 4; }
    static constexpr int reserved(int n) { return words(1)*n; }
    static void pack(int32_t* dst, const int* ids, int n, int base, int tail_rows = 0, int tail_base = 0) {
        auto* offsets = dst + 2*n;
        int count = 0;
        for (int i = 0; i < n; ++i) {
            if (!i || ids[i] != ids[i-1]) offsets[count++] = i;
            dst[i] = ids[i];
            dst[n+i] = offsets[count-1];
        }
        while (count <= n) offsets[count++] = n;
        offsets[n+1] = base;
        offsets[n+2] = n - tail_rows;
        offsets[n+3] = tail_base;
    }
    static GdnIndex view(const GdnSlot* states, const int32_t* layout, int n) {
        return {states, layout, layout+n, layout+2*n, layout+3*n+1, 0, n};
    }
};

// Deferred FP32 inputs for an indexed window. Arrays are [layer, row, channel].
// Verification selects the row with *idx.hbase at launch, so every pipeline
// group can share the same captured graph. Commit uses the saved index.
struct GdnReplay {
    static constexpr int head_size = 128;
    float* qkv = nullptr;    // raw convolution inputs
    float* key = nullptr;    // normalized K, once per key head
    float* delta = nullptr;  // solved update, once per value column
    float* decay = nullptr;  // exp(gate), once per value head
    int rows = 0;            // reserved rows per layer
    // Both graphs must use the same setting. Requires exclusive slots and keep >= 1.
    bool commit_single_matrix = false;

    // Optional indexed-only sidecar. Selected heads stage raw V in delta
    // and beta in measure. Only commit may advance the journal.
    GdnMeasure* measure = nullptr;
    gdn_budget::View budget{};
    int local_layer = 0;

    static constexpr uint64_t floats(uint64_t count, int channels, int hk, int hv) {
        return count * (channels + (hk + hv) * head_size + hv);
    }
    static GdnReplay view(float* data, int layers, int rows, int channels, int hk, int hv) {
        const uint64_t count = uint64_t(layers) * rows;
        float* key = data + count * channels;
        float* delta = key + count * hk * head_size;
        return {data, key, delta, delta + count * hv * head_size, rows};
    }
    GdnReplay layer(int i, int channels, int hk, int hv) const {
        const uint64_t offset = uint64_t(i) * rows;
        return {qkv + offset * channels, key + offset * hk * head_size,
                delta + offset * hv * head_size, decay + offset * hv, rows, commit_single_matrix,
                measure ? measure + offset * hv : nullptr, budget.offset(i), local_layer + i};
    }
};

void gdn_journal_clear(void* journal, int layers, void* stream);
void gdn_journal_flush(float* state, void* journal, int layers, uint64_t state_stride, void* stream);
void gdn_journal_commit(GdnIndex idx, GdnReplay saved, int layers, uint64_t state_stride, void* stream);

void indexed_verdicts(const GdnIndex&, int32_t* dst, const int32_t* mapped, int stride, void* stream);
void indexed_handoff(const GdnIndex&, const float* in, float* out, float* residual, float* pending,
                     float* inject, void* stream);
void gdn_indexed_conv(const GdnIndex&, const float* qkv, const float* weight,
                      float* h, int channels, int hk, int hv, float eps, void* stream, GdnReplay save = {});
void gdn_indexed_step(const GdnIndex&, const float* h, int channels,
                      const float* gate, const float* beta, const float* z,
                      const float* gamma, float eps, float* y, int hk, int hv, void* stream,
                      GdnReplay save = {});
void gdn_indexed_commit_layers(const GdnIndex&, GdnReplay saved, int layers, uint64_t state_stride,
                               int channels, int hk, int hv, void* stream);
void gdn_indexed_commit(const GdnIndex&, const float* qkv, const float* h,
                        int channels, const float* gate, const float* beta, int hk, int hv, void* stream);

}  // namespace strata::kernels
