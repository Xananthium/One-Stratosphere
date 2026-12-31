// Geometric screening of 32-key groups for two-pass QSA, included inside qsa_select.cu's CUDA namespace.
// Scratch belongs to one layer and one slice. A trial that skips too little disables further trials for that slice.
struct GeoState { int active, skipped; };
struct Geo {
    float4* groups;   // max norm of high keys, max norm of low keys, radius about the first high key, spare
    float* anchors;   // [query, group], then -1 if this query needs the group
    GeoState* state;
    int pitch;
};

bool geometry_on(int64_t max_blocks) {
    static_assert(TC_NB == tp::kGeometryPageBlocks && 4 * TPB_T == tp::kGeometryMaxPages,
                  "the scratch page size and screen capacity must match the CUDA tiles");
    static const bool on = [] {
        const char* flag = std::getenv("STRATA_SELECT_GEOMETRY");
        return flag && !std::strcmp(flag, "1");
    }();
    return on && tp::geometry_supported(max_blocks);
}

Geo geo_buffers(void* scratch, const tp::Layout& layout, int64_t max_blocks) {
    auto* base = static_cast<uint8_t*>(scratch);
    return {reinterpret_cast<float4*>(base + layout.groups), reinterpret_cast<float*>(base + layout.anchors),
            reinterpret_cast<GeoState*>(base + layout.state), (int) (max_blocks / TC_NB)};
}

__device__ __forceinline__ bool geo_normal(float x) {
    return x == 0.f || (fabsf(x) >= FLT_MIN && fabsf(x) <= FLT_MAX);
}

// Consecutive logical keys may be physically discontiguous. Read them through the same page table as the scorer.
__global__ void __launch_bounds__(256) geo_groups(QsaKeys pooled, const float2* kn, Geo geo) {
    const int t = threadIdx.x, lane = t % 32, warp = t / 32;
    const int first = blockIdx.x * TC_NB;
    if (!first && !t) *geo.state = {1, 0};
    __shared__ float radius[8];
    const float4 v = reinterpret_cast<const float4*>(pooled.row(first))[lane];
    const float origin[] = {v.x, v.y, v.z, v.w};
    float r2 = 0;
    for (int i = warp; i < TC_NB; i += 8) {
        const float4 key = reinterpret_cast<const float4*>(pooled.row(first + i))[lane];
        const float x[] = {key.x, key.y, key.z, key.w};
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float h = __uint_as_float(tf32_hi(x[j]));
            const float l = __uint_as_float(tf32_hi(x[j] - h));
            const float a = __uint_as_float(tf32_hi(origin[j]));
            const float d = __fsub_ru(fmaxf(a, h), fminf(a, h));
            sum = geo_normal(x[j]) && geo_normal(h) && geo_normal(l) && geo_normal(a) ? __fmaf_ru(d, d, sum) : tp_inf();
        }
#pragma unroll
        for (int d = 16; d; d /= 2) sum = __fadd_ru(sum, __shfl_xor_sync(0xffffffffu, sum, d));
        r2 = fmaxf(r2, sum);
    }
    if (!lane) radius[warp] = r2;
    __syncthreads();
    if (warp) return;
    float2 n = kn[first + lane];
    r2 = radius[lane % 8];
#pragma unroll
    for (int d = 16; d; d /= 2) {
        r2 = fmaxf(r2, __shfl_xor_sync(0xffffffffu, r2, d));
        n.x = fmaxf(n.x, __shfl_xor_sync(0xffffffffu, n.x, d));
        n.y = fmaxf(n.y, __shfl_xor_sync(0xffffffffu, n.y, d));
    }
    if (!lane) geo.groups[blockIdx.x] = make_float4(n.x, n.y, __fsqrt_ru(r2), 0.f);
}

// sum_h relu(q_h . k) = max_S (sum_{h in S} q_h) . k. Its Lipschitz constant is bounded by the
// largest norm among the 16 subset sums. Each warp encloses one direction, including cancellation.
__global__ void __launch_bounds__(TPB_T) geo_screen(const float* q, const int32_t* steps, Geo geo) {
    if (!geo.state->active) return;
    const int t = threadIdx.x, lane = t % 32, mask = t / 32;
    const int32_t* st = steps + blockIdx.x * kStepCount;
    const int n = st[kStepNBid] / TC_NB, width = st[kStepWidth];
    float* anchor = geo.anchors + blockIdx.x * geo.pitch;
    if (n < 32 || width <= 0 || width > 32 * TC_NB * R || st[kStepNKv] <= width) {
        for (int i = t; i < n; i += TPB_T) anchor[i] = -1.f;
        return;
    }
    __shared__ float2 norms[16];
    __shared__ float witness[TPB_T];
    __shared__ float floors[2];
    __shared__ int rejected[TPB_T / 32];
    float hi2 = 0, low2 = 0;
    bool valid = true;
#pragma unroll
    for (int j = lane; j < IDX_DIM; j += 32) {
        float lo = 0, hi = 0;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) if (mask & (1 << h)) {
            const float x = q[(blockIdx.x * IDX_HEADS + h) * IDX_DIM + j];
            const float high = __uint_as_float(tf32_hi(x)), low = __uint_as_float(tf32_hi(x - high));
            valid &= geo_normal(x) && geo_normal(high) && geo_normal(low);
            lo = __fadd_rd(lo, high);
            hi = __fadd_ru(hi, high);
            low2 = __fmaf_ru(low, low, low2);
        }
        const float v = fmaxf(fabsf(lo), fabsf(hi));
        hi2 = __fmaf_ru(v, v, hi2);
    }
    if (__any_sync(0xffffffffu, !valid)) hi2 = tp_inf();
#pragma unroll
    for (int d = 16; d; d /= 2) {
        hi2 = __fadd_ru(hi2, __shfl_xor_sync(0xffffffffu, hi2, d));
        low2 = __fadd_ru(low2, __shfl_xor_sync(0xffffffffu, low2, d));
    }
    if (!lane) norms[mask] = make_float2(__fsqrt_ru(hi2), __fsqrt_ru(low2));
    __syncthreads();
    float z = 0, a = 0, c = 0;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        a = __fadd_ru(a, norms[1 << h].x);
        c = __fadd_ru(c, norms[1 << h].y);
    }
#pragma unroll
    for (int i = 1; i < 16; ++i) z = fmaxf(z, norms[i].x);
    // A group with high/low norm bounds H,L and radius r has deviation at most
    // z*r + (gamma1 + gamma3)*a*H + (1+gamma3)*(a*L + c*H) from its S1 anchor.
    // 2^-12 and 1+2^-10 exceed those rounding coefficients under qsa_two_pass.hpp's MMA model.
    float upper[4];
    float best = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = t + k * TPB_T;
        upper[k] = tp_inf();
        if (i >= n) continue;
        const float4 g = geo.groups[i];
        const float A = __fmul_ru(a, g.x);
        const float B = __fmaf_ru(a, g.y, __fmul_ru(c, g.x));
        if (!(__fadd_ru(A, B) < FLT_MAX / 2) || !(g.z <= FLT_MAX) || !(anchor[i] >= 0 && anchor[i] <= FLT_MAX)) continue;
        const float round = __fmaf_ru(0x1p-12f, A, __fmaf_ru(1.f + 0x1p-10f, B, 4 * tp::kAbs));
        const float margin = __fmaf_ru(z, g.z, round);
        if (!(margin <= tp::kMaxEps)) continue;
        upper[k] = __fadd_ru(anchor[i], margin);
        best = fmaxf(best, __fsub_rd(anchor[i], margin));
    }
    // Each bucket supplies one distinct page of TC_NB * R cells. Sort the 32 lower bounds
    // descending and take the first rank that covers width. A second warp rotates the buckets
    // between rows to split periodic collisions. Each floor stands alone, so their max is safe.
    witness[t] = best;
    __syncthreads();
    if (mask < 2) {
        best = witness[lane];
#pragma unroll
        for (int w = 1; w < TPB_T / 32; ++w)
            best = fmaxf(best, witness[32 * w + ((lane + mask * w) & 31)]);
#pragma unroll
        for (int span = 2; span <= 32; span *= 2) {
#pragma unroll
            for (int d = span / 2; d; d /= 2) {
                const float peer = __shfl_xor_sync(0xffffffffu, best, d);
                const bool keep_max = ((lane & span) == 0) == ((lane & d) == 0);
                best = keep_max ? fmaxf(best, peer) : fminf(best, peer);
            }
        }
        if (lane == (width - 1) / (TC_NB * R)) floors[mask] = best;
    }
    __syncthreads();
    const float cutoff = fmaxf(floors[0], floors[1]);
    int count = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i = t + k * TPB_T;
        const bool reject = i < n && upper[k] < cutoff;
        if (i < n && !reject) anchor[i] = -1.f;
        count += reject;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    count = __reduce_add_sync(0xffffffffu, count);
#else
#pragma unroll
    for (int d = 16; d; d /= 2) count += __shfl_xor_sync(0xffffffffu, count, d);
#endif
    if (!lane) rejected[mask] = count;
    __syncthreads();
    if (!t) {
        int total = 0;
#pragma unroll
        for (int w = 0; w < TPB_T / 32; ++w) total += rejected[w];
        atomicAdd(&g_tp_stats[tp::kGeoEligible], (unsigned long long) n);
        if (total) atomicAdd(&g_tp_stats[tp::kGeoReject], (unsigned long long) total);
    }
}
