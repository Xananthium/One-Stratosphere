#pragma once

#include "strata/kernels/draft_exit.hpp"
#include "strata/kernels/draft_budget.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/sampler.hpp"

namespace strata::kernels {

// One column of a replay. All pointers belong to the slot, including the
// attention partials and the sparse proposal list kept for the verifier.
struct MtpRow {
    QsaAttnPools kv;
    uint8_t *host_k, *host_v;
    float* scratch;
    int32_t* tokens;
    float* probabilities;
    const SamplerParams* params;  // null for greedy
    int32_t *history, *q;
    void* candidates;
    int depth, j;
    float min_p;
    DraftProgress draft{};
    float* features = nullptr;
    int window = 0;  // positive: recent cells only; zero: all visible cells
};

#if STRATA_CUDA_DRAFT_EXIT
struct MtpInput {
    MtpRow row;
    const float* residual;
    int token, cell, rope_base;
};

struct MtpInputs {
    static constexpr int capacity = 4;
    MtpInput lane[capacity];
};

cudaError_t mtp_gather(const MtpInputs& inputs, int n, MtpRow* rows, float* residual, int stride,
                       int32_t* tokens, int32_t* steps, int32_t* positions, int heads, cudaStream_t stream);
cudaError_t mtp_begin_loop(cudaStream_t stream, cudaGraph_t& graph, cudaGraphConditionalHandle& handle);
void mtp_advance(cudaGraphConditionalHandle handle, MtpRow* rows, int n, int32_t* tokens,
                 int32_t* steps, int32_t* positions, int heads, const int32_t* ids,
                 const float* probabilities, cudaStream_t stream);

void mtp_append(const MtpRow* rows, int n, const float* k, const float* v, const int32_t* steps,
                const QsaShapes& shape, cudaStream_t stream);
bool mtp_attention_supported();
// With null ids each row reads its contiguous suffix [n_kv - width, n_kv).
void mtp_attention(const MtpRow* rows, int n, const float* q, const int32_t* ids,
                   const int32_t* steps, int64_t cap, const QsaShapes& shape,
                   float* output, cudaStream_t stream);
void mtp_sample(MtpRow* rows, int n, float* logits, int nv, const int32_t* vocab,
                const int32_t* inverse, int full_vocab, const int32_t* steps, int32_t* ids,
                float* probabilities, int gate_pick, float scale, cudaStream_t stream);
#endif

}  // namespace strata::kernels
