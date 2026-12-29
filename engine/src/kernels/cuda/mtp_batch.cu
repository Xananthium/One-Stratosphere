#include "strata/kernels/mtp_batch.hpp"

#if STRATA_CUDA_DRAFT_EXIT
#include "q4_pack.cuh"

namespace strata::kernels {
namespace {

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
        reinterpret_cast<int4*>(steps)[t] = make_int4(in.cell, size, size / 4, size);
    }
}

// One warp per slot. A stopped slot has no next cell, a zero attention
// width and a valid embedding/rotary index for the remaining dense passes.
__global__ void advance(cudaGraphConditionalHandle handle, MtpRow* rows, int32_t* tokens,
                        int32_t* steps, int32_t* positions, int heads, const int32_t* ids,
                        const float* probabilities) {
    const int t = threadIdx.y, lane = threadIdx.x;
    auto& r = rows[t];
    int more = 0;
    if (lane == 0 && r.j < r.depth) {
        const float p = probabilities[t];
        const int j = r.j++;
        r.tokens[j] = ids[t];
        r.probabilities[j] = p;
        more = r.j < r.depth && (!(r.min_p > 0.0f) || p >= r.min_p);
        if (!more) r.j = r.depth;
    }
    more = __shfl_sync(0xffffffffu, more, 0);
    for (int i = t * heads + lane; i < (t + 1) * heads; i += 32)
        positions[i] = more ? positions[i] + 1 : 0;
    if (lane == 0) {
        tokens[t] = more ? ids[t] : 0;
        const int size = more ? steps[t * kStepCount] + 2 : 0;
        reinterpret_cast<int4*>(steps)[t] = make_int4(more ? size - 1 : 0, size, size / 4, size);
    }
    const int any = __syncthreads_or(more);
    if (lane == 0 && t == 0) cudaGraphSetConditional(handle, any);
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
    advance<<<1, dim3(32, n), 0, stream>>>(handle, rows, tokens, steps, positions, heads, ids, probabilities);
}

void mtp_append(const MtpRow* rows, int n, const float* k, const float* v, const int32_t* steps,
                const QsaShapes& shape, cudaStream_t stream) {
    append<<<dim3(shape.n_head_kv, 256 / QK4_0, n * 2), 32, 0, stream>>>(
        rows, k, v, steps, shape.n_head_kv, shape.page_size);
}

}  // namespace strata::kernels
#endif
