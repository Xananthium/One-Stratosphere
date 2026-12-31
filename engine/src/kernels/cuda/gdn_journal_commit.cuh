#pragma once
#include "gdn_budget.cuh"
#include <cmath>

// Included by verify_kernels.cu. Each block owns one log, including its
// selected matrix. Selection and every later mutation happen at retirement.
namespace strata::kernels {
namespace journal_commit {

constexpr int hk = core::kCompiledGeometry.ssm_k_heads;
constexpr int hv = core::kCompiledGeometry.ssm_v_heads;
constexpr int logs = sizeof(GdnJournal::log) / sizeof(GdnLog);
static_assert(sizeof(GdnLog::entry) == gdn_budget::max_capacity * sizeof(GdnEntry));
static_assert(logs == 48);

// Each block makes this transition only after publishing a full accepted
// cycle. A rejected draft can neither disable a head nor re-enable it.
__device__ int dense_interval(gdn_budget::Counter& c, bool useful) {
    auto cold = atomicAdd(&c.cold, 0ull);
    for (;;) {
        const auto next = gdn_budget::next_cold(cold, useful);
        const auto old = atomicCAS(&c.cold, cold, next);
        if (old == cold) return int(next) * gdn_budget::max_capacity;
        cold = old;
    }
}

// Restore the exact dense recurrence, including gdn_step_split_kernel's
// four partial dots and their summation order. Never replay an approximate
// delta. Selected heads stage the raw value vector in saved.delta.
template<bool RESET>
__device__ __forceinline__ void materialize(float* state, GdnLog& log, int head, int count,
                                            const GdnReplay& saved, size_t start, int n) {
    __shared__ float sk[S], partial[RG][S];
    const int col = threadIdx.x, rg = threadIdx.y;
    const int pitch = hv * S;
    float* base = state + rg * RPG * pitch + head * S + col;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * pitch];
    for (int t = 0; t < count + n; ++t) {
        const bool old = t < count;
        const size_t row = old ? 0 : start + (t - count);
        const size_t at = row * hv + head;
        const float* key = old ? log.entry[t].key : saved.key + (row * hk + head % hk) * S;
        const float value = old ? log.entry[t].value[col] : saved.delta[at * S + col];
        const float decay = old ? log.entry[t].decay : saved.decay[at];
        const float beta = old ? log.entry[t].beta : saved.measure[at].beta;
        __syncthreads();
        if (!rg) sk[col] = key[col];
        __syncthreads();
        float kv = 0.f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        partial[rg][col] = kv;
        __syncthreads();
        const float dot = partial[0][col] + partial[1][col] + partial[2][col] + partial[3][col];
        const float delta = (value - decay * dot) * beta;
#pragma unroll
        for (int r = 0; r < RPG; ++r)
            s[r] = fmaf(decay, s[r], sk[rg * RPG + r] * delta);
    }
    // A newly selected head already has its accepted rows in the matrix.
    if (count + n) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * pitch] = s[r];
    }
    if constexpr (!RESET) {
        __shared__ float squares[RG * S / 32];
        float sum = 0.f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) sum = fmaf(s[r], s[r], sum);
        for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
        if (col % 32 == 0) squares[(rg * S + col) / 32] = sum;
        __syncthreads();
        if (!rg && !col) {
            float initial = 0.f;
            for (float x : squares) initial += x;
            log.initial = initial;
            log.count = 0;
            log.head = head + 1;
            log.useful = 0;
        }
    }
}

__global__ void __launch_bounds__(S * RG)
commit_kernel(GdnIndex idx, GdnReplay saved, uint64_t state_stride) {
    const int first = idx.first[blockIdx.y];
    if (first == idx.rows) return;
    const auto slot = idx.table[idx.slots[first]];
    if (!slot.journal) return;
    const int n = *slot.accepted;
    if (n <= 0) return;

    const int z = blockIdx.z;
    GdnLog& log = slot.journal[saved.local_layer + z].log[blockIdx.x];
    const size_t start = size_t(z) * saved.rows + *idx.hbase + first;
    float* state = slot.state + idx.layer + z * state_stride;
    const int head = blockIdx.x, count = log.count;
    auto& feedback = saved.budget.offset(z).heads[head];
    const bool dense = log.head <= 0;
    if (dense) {
        // The ordinary dense kernel already published these accepted rows.
        __syncthreads();
        if (!threadIdx.x && !threadIdx.y) {
            atomicAdd(&feedback.dense, static_cast<gdn_budget::Count>(n));
            if (count > n) log.count = count - n;
        }
        if (count <= n) materialize<false>(state, log, head, 0, saved, start, 0);
        return;
    }

    const bool append = count + n <= gdn_budget::max_capacity;
    if (append) {
        for (int t = threadIdx.y; t < n; t += RG) {
            GdnEntry& e = log.entry[count + t];
            const int i = threadIdx.x;
            e.key[i] = saved.key[((start + t) * hk + head % hk) * S + i];
            e.value[i] = saved.delta[((start + t) * hv + head) * S + i];
        }
        // All warps must finish reading the old count before it changes.
        __syncthreads();
    }
    __shared__ int cooldown;
    if (!threadIdx.x && !threadIdx.y) {
        float energy = count ? log.entry[count - 1].energy : log.initial;
        bool useful = log.useful;
        for (int t = 0; t < n; ++t) {
            const size_t at = (start + t) * hv + head;
            const GdnMeasure m = saved.measure[at];
            gdn_budget::observe(saved.budget.offset(z), head, m.live, m.skipped, m.audit, m.rms, m.overflow, m.avoided);
            useful |= m.avoided != 0;
            if (!append) continue;
            GdnEntry& e = log.entry[count + t];
            e.decay = saved.decay[at];
            e.beta = m.beta;
            e.norm_v = sqrtf(m.norm_v2);
            // Maximizing the norm change over the old key projection gives
            // beta * ||V||² / (2 - beta * ||K||²). A nonpositive denominator
            // cannot certify expiry, so keep an infinite reserve.
            const float denom = 2.f - m.beta * m.norm_k2;
            energy = denom > 0.f ? fmaf(e.decay * e.decay, energy, m.beta * m.norm_v2 / denom) : INFINITY;
            e.energy = energy;
        }
        if (append) {
            log.count = count + n;
            log.useful = useful;
        } else {
            cooldown = dense_interval(feedback, useful);
        }
    }
    // Fold the whole accepted prefix directly, including the part that
    // would not fit. Speculative rows beyond the verdict are never read.
    if (!append) {
        materialize<false>(state, log, head, count, saved, start, n);
        if (!threadIdx.x && !threadIdx.y && cooldown) {
            log.head = -1;
            log.count = cooldown;
        }
    }
}

__device__ __forceinline__ void clear_log(GdnLog& log) {
    log.head = 0;
    log.count = 0;
    log.initial = 0.f;
    log.useful = 0;
}

__global__ void __launch_bounds__(S * RG)
flush_kernel(float* state, GdnJournal* journal, uint64_t state_stride) {
    GdnLog& log = journal[blockIdx.y].log[blockIdx.x];
    const int head = log.head - 1, count = log.count;
    if (head >= 0 && count)
        materialize<true>(state + blockIdx.y * state_stride, log, head, count, {}, 0, 0);
    __syncthreads();
    if (!threadIdx.x && !threadIdx.y) clear_log(log);
}

__global__ void clear_kernel(GdnJournal* journal) {
    clear_log(journal[blockIdx.x].log[threadIdx.x]);
}

}  // namespace journal_commit

void gdn_journal_clear(void* journal, int layers, void* stream) {
    if (!journal || layers <= 0) return;
    journal_commit::clear_kernel<<<layers, journal_commit::logs, 0, (cudaStream_t)stream>>>(
        static_cast<GdnJournal*>(journal));
    check("gdn_journal_clear");
}

void gdn_journal_flush(float* state, void* journal, int layers, uint64_t state_stride, void* stream) {
    if (!journal || layers <= 0) return;
    const dim3 grid(journal_commit::logs, layers);
    journal_commit::flush_kernel<<<grid, dim3(S, RG), 0, (cudaStream_t)stream>>>(
        state, static_cast<GdnJournal*>(journal), state_stride);
    check("gdn_journal_flush");
}

void gdn_journal_commit(GdnIndex idx, GdnReplay saved, int layers, uint64_t state_stride, void* stream) {
    if (!saved.measure || layers <= 0 || idx.rows <= 0) return;
    const dim3 grid(journal_commit::logs, idx.rows, layers);
    journal_commit::commit_kernel<<<grid, dim3(S, RG), 0, (cudaStream_t)stream>>>(
        idx, saved, state_stride);
    check("gdn_journal_commit");
}

}  // namespace strata::kernels
