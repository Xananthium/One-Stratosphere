// A bounded final top-k for the prompt scorer. The band pass has already excluded every block
// below the cutoff window. Reuse the result row for compact block IDs until we emit actual cells.
// 2,048 entries cover <=512 definitely winning blocks, 8*128 uncertain scores and the exact tail.
// Overflow still takes the full tile path. All scratch is CTA-local or owned by this call.
constexpr int TP_FINAL = 2048, TP_WORDS = 2050;  // 65,600 blocks including a possible tail

// Exclusive scan of two packed counts (blocks above the threshold, blocks at the threshold).
// Neither half can exceed TP_FINAL, so a single integer addition suffices.
__device__ __forceinline__ unsigned tp_offsets(unsigned v, unsigned* totals) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    unsigned sum = v;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const unsigned x = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += x;
    }
    if (lane == 31) totals[warp] = sum;
    __syncthreads();
    if (!warp) {
        unsigned w = lane < TPB_T / 32 ? totals[lane] : 0u;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const unsigned x = __shfl_up_sync(0xffffffffu, w, d);
            if (lane >= d) w += x;
        }
        if (lane < TPB_T / 32) totals[lane] = w;
    }
    __syncthreads();
    return sum - v + (warp ? totals[warp - 1] : 0u);
}

__global__ void __launch_bounds__(TPB_T) tp_final_kernel(const float* scores, const int32_t* steps,
                                                        int64_t max_blocks, int64_t cap, int32_t* ids,
                                                        const int* tiles) {
    const int64_t qi = blockIdx.x;
    if (tiles[qi / TC_QT]) return;    // full tile: the wide kernel runs after this kernel
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int width = st[kStepWidth], n_bid = st[kStepNBid], nkv = st[kStepNKv];
    int32_t* row = ids + qi * cap;
    if (nkv <= width) {
        for (int i = t; i < nkv; i += TPB_T) row[i] = i;
        return;
    }
    __shared__ uint32_t keys[TP_FINAL], gt[TP_WORDS], eq[TP_WORDS], sums[TPB_T / 32];
    __shared__ int blocks[TP_FINAL], hist[256], aux[2];
    const int n = row[0], tail = nkv - n_bid * R, words = n_bid / 32 + 1;
    for (int i = t; i < n; i += TPB_T) {
        const int b = row[i + 1];
        blocks[i] = b;
        keys[i] = order_key(scores[qi * max_blocks + b]);
    }
    for (int i = t; i < words; i += TPB_T) gt[i] = eq[i] = 0;
    __syncthreads();
    // The original weighted radix selection over just the finalists, after exact rescoring.
    const uint32_t thr = tp_select(keys, blocks, n, width, false, n_bid, tail, hist, aux);
    const int budget = width - aux[1];
    for (int i = t; i < n; i += TPB_T) {
        const int b = blocks[i];
        if (keys[i] >= thr) atomicOr((keys[i] > thr ? gt : eq) + b / 32, 1u << (b % 32));
    }
    __syncthreads();
    // Two bitmaps restore logical order despite the unordered candidate list. Every block
    // before this thread's first one weighs R, since the only partial block comes last.
    const int per = (words + TPB_T - 1) / TPB_T, end = min(words, (t + 1) * per);
    unsigned count = 0;
    for (int i = t * per; i < end; ++i) count += __popc(gt[i]) + (__popc(eq[i]) << 16);
    const unsigned before = tp_offsets(count, sums);
    int tied = (int) (before >> 16) * R;
    int pos = (int) (before & 65535u) * R + min(budget, tied);
    for (int i = t * per; i < end; ++i) {
        const unsigned above = gt[i];
        for (unsigned mask = above | eq[i]; mask; mask &= mask - 1) {
            const int bit = __ffs(mask) - 1, b = 32 * i + bit;
            int take = b == n_bid ? tail : R;
            if (!(above & (1u << bit))) {
                take = min(take, max(0, budget - tied));
                tied += take;
            }
            for (int j = 0; j < take; ++j) row[pos++] = b * R + j;
        }
    }
    if (!t) {
        atomicAdd(&g_tp_stats[tp::kFinalQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kFinalBlocks], (unsigned long long) n);
    }
}
