#include "strata/kernels/mtp_batch.hpp"

#if STRATA_CUDA_DRAFT_EXIT
#include "q4_pack.cuh"
#include "draft_rank.cuh"

namespace strata::kernels {
namespace {

// Record the actual contiguous draft span when publishing the step. The
// attention grid reconstructs each logical cell, including on ring wraps.
__device__ __forceinline__ int4 draft_step(int size, int window) {
    const int width = window > 0 ? min(size, window) : size;
    return make_int4(size ? size - 1 : 0, size, size / 4, width);
}

// Pass the few inputs by value. A second verdict can queue immediately on
// this stream without overwriting mapped staging still in use by the first.
__global__ void gather(MtpInputs inputs, MtpRow* rows, float* residual, int stride,
                       int32_t* tokens, int32_t* steps, int32_t* positions, int heads) {
    const int t = blockIdx.y;
    const auto& in = inputs.lane[t];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < stride) residual[t * stride + i] = in.residual[i];
    if (i < heads) positions[t * heads + i] = in.rope_base + in.cell;
    if (i == 0) {
        rows[t] = in.row;
        tokens[t] = in.token;
        const int size = in.cell + 1;
        reinterpret_cast<int4*>(steps)[t] = draft_step(size, in.row.window);
    }
}

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from vllm/v1/worker/gpu/spec_decode/draft_early_exit.py
// (_draft_early_exit_kernel, cfafcf14164b6e54868c8fe9164c90e72509705d).
// The tile's [request, position] grid fits a warp. Each row has its own
// depth and may opt out. Rank all actual adaptive proposals so far, but
// only charge and predict another step for rows still able to draft.
constexpr int columns = spec::AcceptanceFit::max_steps;
static_assert(columns * MtpInputs::capacity == 32);
constexpr unsigned full = 0xffffffffu;

template<class T>
__device__ T tile_sum(T value) {
    for (int offset = columns; offset < 32; offset *= 2)
        value += __shfl_xor_sync(full, value, offset);
    return value;
}

__device__ bool draft_again(const DraftProgress& d, int col, bool adaptive, bool candidate) {
    const int budget = tile_sum(adaptive ? d.plan.budget : 0);
    if (budget <= 0) return false;
    const float threshold = tile_sum(candidate ? d.plan.threshold : 0.0f);
    if (!(threshold > 0.0f)) return true;

    const bool drafted = adaptive && col < d.drafted;
    const int count = __popc(__ballot_sync(full, drafted));
    float edge = 0.0f;
    if (budget <= count) {
        // The bit patterns of nonnegative survival probabilities sort like
        // their values. Find the largest one reached by at least budget lanes.
        const int bits = drafted ? __float_as_int(d.survival[col]) : -1;
        // score_draft multiplies by a probability at each step, so each
        // request's eight survival values (including padding) are ordered.
        static_assert(columns == 8 && MtpInputs::capacity == 4);
        const int key = max(0, min(__float_as_int(1.0f), bits));
        const int sorted = draft_rank::merge(key);
        edge = __int_as_float(__shfl_sync(full, sorted, budget - 1));
    }
    // Spare capacity still costs the slot's frozen verifier row price.
    if (candidate) edge = fmaxf(edge, d.plan.row_price);
    const float predicted = candidate ? d.survival[d.drafted - 1] * d.confidence : 0.0f;
    const float delta = predicted - edge;
    const float gain = tile_sum(delta < 0.0f ? 0.0f : delta);  // preserve a real NaN
    return !(gain < threshold);
}

// A stopped slot has no next cell, a zero attention width and a valid
// embedding/rotary index for the remaining dense passes.
__global__ void advance(cudaGraphConditionalHandle handle, MtpRow* rows, int n, int32_t* tokens,
                        int32_t* steps, int32_t* positions, int heads, const int32_t* ids,
                        const float* probabilities) {
    const int t = threadIdx.x / columns, col = threadIdx.x % columns;
    auto& r = rows[t < n ? t : 0];
    const int j = r.j;
    const bool live = t < n && j < r.depth;
    const float p = live ? probabilities[t] : 0.0f;
    const bool adaptive = t < n && r.params && r.draft.plan.budget >= 0;
    bool more = live && j + 1 < r.depth && (adaptive || !(r.min_p > 0.0f) || p >= r.min_p);
    if (__any_sync(full, adaptive && more)) {
        const bool keep = draft_again(r.draft, col, adaptive, adaptive && more);
        if (adaptive) more &= keep;
    }
    const int any = __any_sync(full, more);
    if (t >= n) return;
    for (int i = t * heads + col; i < (t + 1) * heads; i += columns)
        positions[i] = more ? positions[i] + 1 : 0;
    if (col == 0) {
        if (live) {
            r.tokens[j] = ids[t];
            r.probabilities[j] = p;
            r.j = more ? j + 1 : r.depth;
        }
        tokens[t] = more ? ids[t] : 0;
        const int size = more ? steps[t * kStepCount] + 2 : 0;
        reinterpret_cast<int4*>(steps)[t] = draft_step(size, r.window);
        if (t == 0) cudaGraphSetConditional(handle, any);
    }
}

// Same Q4_0 packing as kv_append_q4_steps. A ring's physical page may
// wrap, while the host mirror is always indexed by the logical page.
__global__ void append(const MtpRow* rows, const float* k, const float* v,
                       const int32_t* steps, int heads, int page_size) {
    const int t = blockIdx.z / 2;
    const auto& r = rows[t];
    if (r.j >= r.depth) return;
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const bool value = blockIdx.z & 1;
    const int cell = steps[t * kStepCount];
    const int block = cell / page_size;
    const int page = r.kv.page_table[block];
    uint8_t byte;
    const float x = (value ? v : k)[(t * heads + h) * 256 + b * QK4_0 + lane];
    const uint16_t d = q4_group(x, lane, byte);
    if (page >= 0)
        q4_store(const_cast<uint8_t*>(value ? r.kv.v_q4 : r.kv.k_q4),
                 ((int64_t)page * heads + h) * page_size + cell % page_size, b, lane, d, byte);
    if (r.host_k)
        q4_store(value ? r.host_v : r.host_k, ((int64_t)block * heads + h) * page_size + cell % page_size,
                 b, lane, d, byte);
}

}  // namespace

cudaError_t mtp_gather(const MtpInputs& inputs, int n, MtpRow* rows, float* residual, int stride,
                       int32_t* tokens, int32_t* steps, int32_t* positions, int heads, cudaStream_t stream) {
    gather<<<dim3((stride + 255) / 256, n), 256, 0, stream>>>(inputs, rows, residual, stride,
                                                            tokens, steps, positions, heads);
    return cudaGetLastError();
}

cudaError_t mtp_begin_loop(cudaStream_t stream, cudaGraph_t& graph, cudaGraphConditionalHandle& handle) {
    cudaError_t e = cudaGraphCreate(&graph, 0);
    if (e != cudaSuccess) return e;
    e = cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault);
    if (e != cudaSuccess) return e;
    cudaGraphNode_t loop;
    cudaGraphNodeParams node{};
    node.type = cudaGraphNodeTypeConditional;
    node.conditional.handle = handle;
    node.conditional.type = cudaGraphCondTypeWhile;
    node.conditional.size = 1;
#if CUDART_VERSION >= 13000
    e = cudaGraphAddNode(&loop, graph, nullptr, nullptr, 0, &node);
#else
    e = cudaGraphAddNode(&loop, graph, nullptr, 0, &node);
#endif
    if (e != cudaSuccess) return e;
    return cudaStreamBeginCaptureToGraph(stream, node.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                         cudaStreamCaptureModeThreadLocal);
}

void mtp_advance(cudaGraphConditionalHandle handle, MtpRow* rows, int n, int32_t* tokens,
                 int32_t* steps, int32_t* positions, int heads, const int32_t* ids,
                 const float* probabilities, cudaStream_t stream) {
    advance<<<1, 32, 0, stream>>>(handle, rows, n, tokens, steps, positions, heads, ids, probabilities);
}

void mtp_append(const MtpRow* rows, int n, const float* k, const float* v, const int32_t* steps,
                const QsaShapes& shape, cudaStream_t stream) {
    append<<<dim3(shape.n_head_kv, 256 / QK4_0, n * 2), 32, 0, stream>>>(
        rows, k, v, steps, shape.n_head_kv, shape.page_size);
}

}  // namespace strata::kernels
#endif
