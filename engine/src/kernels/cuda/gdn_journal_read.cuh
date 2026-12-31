#pragma once
#include "gdn_budget.cuh"

namespace strata::kernels::journal {

__device__ __forceinline__ const GdnLog* find(const GdnJournal& layer, int head) {
    return layer.log[head].head > 0 ? &layer.log[head] : nullptr;
}

__device__ __forceinline__ float dot(float4 a, float4 b) {
    float x = a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
#pragma unroll
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}
__device__ __forceinline__ float4 madd(float4 x, float c, float4 v) {
    return {fmaf(c,v.x,x.x), fmaf(c,v.y,x.y), fmaf(c,v.z,x.z), fmaf(c,v.w,x.w)};
}
__device__ __forceinline__ float4 scale(float4 x, float c) {
    return {x.x*c, x.y*c, x.z*c, x.w*c};
}

// q' S_j = beta_j (q' k_j) v_j' + a_j (q - beta_j (q' k_j) k_j)' S_{j-1}.
// Transport q backwards, so a sufficiently small old contribution never
// touches the dense checkpoint. Each warp owns one proposed output, including
// all earlier proposals in this slot. Only commit publishes accepted writes.
__device__ __forceinline__ void read(const GdnLog& log, const float* state, const float* h,
        int C, const float* gate, const float* beta, float* y, int n, int head,
        GdnReplay save, size_t saved_first, float eps) {
    constexpr int D = 128, HK = 16, HV = 48;
    const int lane = threadIdx.x;
    const int x = lane * 4;
    const int q = (head % HK) * D + x;
    const int v = 2 * HK * D + head * D + x;
    for (int t = blockIdx.y * 4 + threadIdx.y; t < n; t += 16) {
        const size_t at = (saved_first + t) * HV + head;
        const float* ht = h + t*C;
        const float4 kt = *reinterpret_cast<const float4*>(ht + HK*D + q);
        const float4 vt = *reinterpret_cast<const float4*>(ht + v);
        *reinterpret_cast<float4*>(save.delta + at*D + x) = vt;
        const float norm_k2 = dot(kt,kt), norm_v2 = dot(vt,vt);
        gdn_budget::Plan plan{};
        if (!lane) {
            plan = gdn_budget::plan(save.budget, head);
            save.decay[at] = __expf(gate[t*HV + head]);
        }
        const bool audit = __shfl_sync(0xffffffff, int(plan.audit), 0);
        const int cap = __shfl_sync(0xffffffff, plan.capacity, 0);
        // One sqrt(D) comes from the query scale and one from RMS distance.
        float remaining = __shfl_sync(0xffffffff, plan.tolerance, 0) * D * sqrtf(eps);
        float4 r = *reinterpret_cast<const float4*>(ht + q);
        float4 candidate{}, full{};
        int skipped = 0, live = t + 1;
        bool expired = false;
        for (int j = t; j >= 0; --j) {
            const float4 k = *reinterpret_cast<const float4*>(h + j*C + HK*D + q);
            const float4 val = *reinterpret_cast<const float4*>(h + j*C + v);
            const float coef = beta[j*HV + head] * dot(r,k);
            r = scale(madd(r, -coef, k), __expf(gate[j*HV + head]));
            candidate = madd(candidate, coef, val);
        }
        full = candidate;
        for (int j = log.count; j >= 0; --j) {
            if (!expired && live <= cap) {
                const float energy = j ? log.entry[j-1].energy : log.initial;
                if (dot(r,r) * energy <= remaining * remaining) {
                    expired = true;
                    skipped += j;
                    if (!audit) break;
                }
            }
            if (!j) break;
            const GdnEntry& e = log.entry[j-1];
            const float4 k = *reinterpret_cast<const float4*>(e.key + x);
            const float coef = e.beta * dot(r,k);
            r = scale(madd(r, -coef, k), e.decay);
            if (!expired) ++live;
            const float cost = fabsf(coef) * e.norm_v;
            const bool omit = !expired && live <= cap && cost <= remaining;
            if (omit) {
                remaining -= cost;
                ++skipped;
            }
            if (audit || (!expired && !omit)) {
                const float4 val = *reinterpret_cast<const float4*>(e.value + x);
                if (!expired && !omit) candidate = madd(candidate, coef, val);
                if (audit) full = madd(full, coef, val);
            }
        }
        if (!expired || audit) {
            // The state is interleaved by head. Each lane owns four columns.
            float4 anchor{};
#pragma unroll 4
            for (int j = 0; j < D; j += 4) {
                const float* row = state + (j*HV + head)*D + x;
                const float a[] = {r.x, r.y, r.z, r.w};
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    anchor = madd(anchor, __shfl_sync(0xffffffff, a[k], j/4),
                                  *reinterpret_cast<const float4*>(row + k*HV*D));
            }
            if (!expired) candidate = madd(candidate, 1.f, anchor);
            if (audit) full = madd(full, 1.f, anchor);
        }
        float rms = 0.f;
        if (audit) {
            const float4 u = scale(candidate, rsqrtf(dot(candidate,candidate) + D*D*eps));
            const float4 w = scale(full, rsqrtf(dot(full,full) + D*D*eps));
            const float4 d = madd(u, -1.f, w);
            rms = sqrtf(dot(d,d));
        }
        if (!lane) save.measure[at] = {beta[t*HV + head], norm_k2, norm_v2, rms,
                                       live, skipped, int(audit), int(live > cap), int(expired && !audit)};
        *reinterpret_cast<float4*>(y + (t*HV + head)*D + x) = scale(candidate, rsqrtf(float(D)));
    }
}

} // namespace strata::kernels::journal
