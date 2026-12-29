#pragma once
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"

namespace strata::kernels {

// One immutable table per local layer. Like vLLM's token_to_req, the
// device row map changes on replay. Pool addresses stay in the table.
struct QsaSlot {
    QsaAttnPools kv;
    QsaIndexerBuffers index;
    float* snapshot;
    const int32_t* verdict;
    int rope_base;
};

struct QsaBatch {
    const QsaSlot* layer = nullptr;
    const int32_t* slots = nullptr;
    int rows = 0;
};

// Q4_0 writes and indexer updates share one grid. The verdict replays
// accepted positions only, with the row map saved for that window.
void qsa_prepare_q4(QsaBatch batch, const float* raw, const float* gamma, float eps,
                    const float* k, const float* v, const int32_t* steps, const QsaShapes& shape,
                    int max_cells, const RopeScaling& scaling, void* stream);
void qsa_commit_index(QsaBatch batch, const float* raw, const float* gamma, float eps,
                      int max_cells, const RopeScaling& scaling, void* stream);
void qsa_indexed_scores(QsaBatch batch, const float* q, const int32_t* steps,
                        int64_t max_blocks, float* scores, void* stream);
// Scratch belongs to this window. Selection finishes on the attention
// stream before attention reuses the same buffer for partial results.
void qsa_indexed_topk(const float* scores, const int32_t* steps, int rows, int64_t max_blocks,
                      int64_t cap, const QsaShapes& s, int32_t* ids, float* scratch,
                      uint64_t scratch_floats_per_row, void* stream);
void qsa_indexed_attention(QsaBatch batch, const float* q, const int32_t* ids,
                           const int32_t* steps, int64_t cap, const QsaShapes& shape,
                           float* scratch, float* output, void* stream);

}  // namespace strata::kernels
