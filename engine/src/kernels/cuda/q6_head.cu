// SM86 projections preserving native_mmvq's dot products and reduction order.
// Only the Q6_K vocabulary heads change weight layout, in place at startup.
#include "strata/kernels/q6_head.hpp"
#include "strata/kernels/q6_lookup.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "s26_tsum.cuh"
#include "iq_prmt.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <type_traits>

namespace strata::kernels {
namespace {

constexpr int kWidth = 2560, kVocab = 248320, kBlocks = kWidth / 256;
constexpr int kWarps = 4;
constexpr int kGate = 6144, kQkv = 10240, kQuery = 12288;
static_assert(kGate % kWarps == 0 && kQkv % kWarps == 0 && kQuery % kWarps == 0);
struct Q81 { half2 ds; int qs[8]; };
struct Q6K { uint16_t ql[64], qh[32]; int8_t scales[16]; half d; };
static_assert(sizeof(Q81) == 36 && sizeof(Q6K) == 210);

struct alignas(16) X { int a, b; float da, db; };
struct Compact { int2 qs[32]; float2 ds[4]; };
struct W { int a, b, sa, sb; float d; };
static_assert(kBlocks * 32 * sizeof(X) <= kWidth * sizeof(float));
static_assert(sizeof(Compact) == 8 * sizeof(Q81));

// The two lanes sharing a qh word in GGUF consume disjoint pairs of bits
// in each nibble. Give each lane its own word by pairing adjacent K blocks.
// 416 bytes per pair, then the 4 bytes of FP16 factors in a separate plane.
constexpr int kDraft = 106299, kTile = 16, kPairs = kBlocks / 2;
constexpr int kRowBytes = kBlocks * sizeof(Q6K);
struct Pair { uint2 lo[32]; unsigned hi[32]; char4 scales[8]; };
static_assert(kBlocks % 2 == 0 && sizeof(Pair) == 416);
static_assert(kPairs * (sizeof(Pair) + sizeof(ushort2)) == kRowBytes);
static_assert(kRowBytes % sizeof(unsigned) == 0 && kTile * kRowBytes <= 48 * 1024);

__device__ __forceinline__ unsigned pair16(const uint16_t* p) { return p[0] | (unsigned(p[1]) << 16); }

// One block owns the whole tile on both sides. Stage all input bytes
// before the first write, so conversion needs no second weight image.
__global__ void stripe(uint8_t* data, int rows) {
    __shared__ unsigned tmp[kTile * kRowBytes / sizeof(unsigned)];
    const int first = blockIdx.x * kTile;
    const int count = min(kTile, rows - first);  // 11 rows in the last draft tile
    data += first * kRowBytes;
    for (int i = threadIdx.x; i < count * (kRowBytes / 4); i += blockDim.x)
        tmp[i] = reinterpret_cast<unsigned*>(data)[i];
    __syncthreads();
    auto* out = reinterpret_cast<Pair*>(data);
    auto* d = reinterpret_cast<ushort2*>(out + count * kPairs);
    const int lane = threadIdx.x % 32;
    for (int i = threadIdx.x / 32; i < count * kPairs; i += blockDim.x / 32) {
        const Q6K* q = reinterpret_cast<const Q6K*>(tmp) + 2 * i;
        Pair& p = out[i];
        const int h = 2 * (8 * (lane / 16) + lane % 8);
        const int shift = 2 * ((lane % 16) / 8);
        const unsigned a = pair16(q[0].qh + h) >> shift;
        const unsigned b = pair16(q[1].qh + h) >> shift;
        p.lo[lane] = {pair16(q[0].ql + 2 * lane), pair16(q[1].ql + 2 * lane)};
        p.hi[lane] = (a & 0x33333333u) | ((b & 0x33333333u) << 2);
        if (lane < 8) {
            const int j = 8 * (lane / 4) + lane % 4;
            p.scales[lane] = {q[0].scales[j], q[0].scales[j + 4], q[1].scales[j], q[1].scales[j + 4]};
        }
        if (lane == 0) d[i] = {__half_as_ushort(q[0].d), __half_as_ushort(q[1].d)};
    }
}

// Both layouts pair the same Q8_1 blocks as B6X<Q6KTraits>::xload.
// Compact stores a pair of scales once for the eight lanes that share it.
template<typename Layout>
__global__ void pack(const Q81* __restrict__ q, Layout* __restrict__ out, int cols) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int pos = tid / 32, lane = tid % 32;
    if (pos >= kBlocks * cols) return;
    const int i = (pos % cols) * (kWidth / 32) + (pos / cols) * 8 + 4 * (lane / 16) + (lane % 16) / 8;
    const X x{q[i].qs[lane % 8], q[i + 2].qs[lane % 8], __low2float(q[i].ds), __low2float(q[i + 2].ds)};
    if constexpr (std::is_same_v<Layout, X>) {
        out[tid] = x;
    } else {
        out[pos].qs[lane] = {x.a, x.b};
        if (lane % 8 == 0) out[pos].ds[lane / 8] = {x.da, x.db};
    }
}

// A single token needs no additional workspace, including NativeHead::run.
__device__ __forceinline__ X activation(const Q81* q, int pos, int lane) {
    const int i = pos * 8 + 4 * (lane / 16) + (lane % 16) / 8;
    return {q[i].qs[lane % 8], q[i + 2].qs[lane % 8], __low2float(q[i].ds), __low2float(q[i + 2].ds)};
}

__device__ __forceinline__ X activation(const X* x, int pos, int lane) { return x[pos * 32 + lane]; }
__device__ __forceinline__ X activation(const Compact* x, int pos, int lane) {
    const int2 q = x[pos].qs[lane];
    const float2 d = x[pos].ds[lane / 8];
    return {q.x, q.y, d.x, d.y};
}

__device__ __forceinline__ int sub32(unsigned x) { return (x + 0x60606060u) ^ 0x80808080u; }
__device__ __forceinline__ W expand(unsigned lo, unsigned hi, int sa, int sb, float d) {
    const int a = sub32((lo & 0x0f0f0f0f) | ((hi << 4) & 0x30303030));
    const int b = sub32(((lo >> 4) & 0x0f0f0f0f) | (hi & 0x30303030));
    return {a, b, sa, sb, d};
}

__device__ __forceinline__ W raw(const Q6K* q, int lane) {
    const int sc = 8 * (lane / 16) + (lane % 16) / 4;
    const unsigned lo = pair16(q->ql + 2 * lane);
    const unsigned hi = pair16(q->qh + 2 * (8 * (lane / 16) + lane % 8)) >> (2 * ((lane % 16) / 8));
    return expand(lo, hi, q->scales[sc], q->scales[sc + 4], __half2float(q->d));
}

template<int Rows>
__device__ __forceinline__ W load(const Q6K* weights, int row, int k, int lane) {
    return raw(weights + row * kBlocks + k, lane);
}

template<int Rows>
__device__ __forceinline__ W load(const uint8_t* weights, int row, int k, int lane) {
    const int first = (row / kTile) * kTile;
    const int count = Rows % kTile ? min(kTile, Rows - first) : kTile;
    const auto* tile = reinterpret_cast<const Pair*>(weights + first * kRowBytes);
    const int i = (row % kTile) * kPairs + k / 2;
    const Pair& p = tile[i];
    // Stream each weight once so the activation columns can stay hot in L1.
    const auto* factors = reinterpret_cast<const ushort2*>(tile + count * kPairs);
    const uint2 lo = __ldcs(&p.lo[lane]);
    const unsigned hi = __ldcs(&p.hi[lane]);
    const char4 sc = __ldcs(&p.scales[lane / 4]);
    const ushort2 d = __ldcs(factors + i);
    return (k & 1) ? expand(lo.y, hi >> 2, sc.z, sc.w, __half2float(__ushort_as_half(d.y)))
                   : expand(lo.x, hi, sc.x, sc.y, __half2float(__ushort_as_half(d.x)));
}

__device__ __forceinline__ float scaled(int a, int b, int scale) {
    // native_mmvq's i2f_small: |dot * scale| <= 4 * 32 * 128 * 128 < 2^22,
    // so the float bits of 1.5 * 2^23 + dot * scale have unit spacing.
    return __int_as_float(STRATA_DP4A(a, b, 0) * scale + 0x4b400000) - 12582912.0f;
}

__device__ __forceinline__ float dot(const W& w, X x, float acc) {
    float sum = __fmul_rn(x.da, scaled(w.a, x.a, w.sa));
    sum = __fmaf_rn(x.db, scaled(w.b, x.b, w.sb), sum);
    return __fmaf_rn(w.d, sum, acc);
}

template<int Cols, int Rows, typename Weight, typename Layout>
__launch_bounds__(128)
__global__ void project(const Weight* __restrict__ weights, const Layout* __restrict__ x, float* __restrict__ logits) {
    const int lane = threadIdx.x % 32, row = kWarps * blockIdx.x + threadIdx.x / 32;
    if constexpr (Rows % kWarps) if (row >= Rows) return;  // whole warps only
    constexpr int P = s26ts::pow2_ceil(Cols);
    float sum[P] = {};
    // Fold each virtual warp into the running sum as soon as its blocks
    // have been consumed: (0,4,8), (1,5,9), (2,6), (3,7), in that order.
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        W w[3];
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if (v + 4 * j < kBlocks) w[j] = load<Rows>(weights, row, v + 4 * j, lane);
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            float acc = 0;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int k = v + 4 * j;
                if (k < kBlocks) acc = dot(w[j], activation(x, k * Cols + c, lane), acc);
            }
            sum[c] += acc;
        }
    }
    const float value = s26ts::tsum<P>(sum, lane);
    const int col = s26ts::tsum_token<P>(lane);
    // Rows == 0 shares the kernel between both full-grid mixer shapes.
    const int stride = Rows ? Rows : int(gridDim.x) * kWarps;
    if (col < Cols && lane == s26ts::tsum_lane<P>(col)) logits[col * stride + row] = value;
}

// Replay a row's exact reduction in the striped layout. Explicit logit
// bias may promote an arbitrary row or ban every shortlisted token. In
// that case, walk the entire vocabulary for that column. The device draw
// descriptor is refreshed on every indexed replay, including mixed batches.
__global__ void project_selected(const uint8_t* __restrict__ weights, const Q81* __restrict__ q,
                                 const int* __restrict__ ids, float* __restrict__ logits,
                                 const BatchSampleRow* draws, const int* bias, unsigned long long* counts) {
    constexpr int K = q6_lookup::keep;
    static_assert(K % kWarps == 0 && kWidth == q6_lookup::width && kVocab == q6_lookup::vocab);
    const int col = blockIdx.y, lane = threadIdx.x % 32;
    const int i = blockIdx.x * kWarps + threadIdx.x / 32;
    const bool all = draws ? draws[col].params.logit_bias != nullptr : *bias != 0;
    if (i == 0 && lane == 0) atomicAdd(counts + int(all), 1ull);
    q += col * (kWidth / 32);
    for (int at = i; at < (all ? kVocab : K); at += K) {
        const int row = all ? at : ids[col * K + at];
        float sum = 0;
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            float acc = 0;
#pragma unroll
            for (int k = v; k < kBlocks; k += 4)
                acc = dot(load<kVocab>(weights, row, k, lane), activation(q, k, lane), acc);
            sum += acc;
        }
        const float value = s26ts::tplain<16>(sum);
        if (!lane) logits[col * kVocab + row] = value;
    }
}

template<int Cols, int Rows, typename Weight>
void launch(const Weight* w, const Q81* q, void* scratch, float* logits, cudaStream_t s, int rows = Rows) {
    const int grid = (rows + kWarps - 1) / kWarps;
    if constexpr (Cols == 1) {
        project<1, Rows><<<grid, 128, 0, s>>>(w, q, logits);
    } else {
        constexpr bool compact = Rows == kVocab && std::is_same_v<Weight, Q6K>
            ? (Cols == 8 || Cols == 11 || Cols == 12 || Cols >= 14)
            : Cols >= 5;
        auto* x = static_cast<std::conditional_t<compact, Compact, X>*>(scratch);
        pack<<<(kBlocks * Cols + kWarps - 1) / kWarps, 128, 0, s>>>(q, x, Cols);
        project<Cols, Rows><<<grid, 128, 0, s>>>(w, x, logits);
    }
}

template<int Cols>
void dispatch_rows(const void* w, const Q81* q, void* scratch, float* logits, cudaStream_t s, Q6HeadLayout layout, int rows) {
    if constexpr (Cols >= 2) {
        if (rows == kGate || rows == kQkv || rows == kQuery)
            return launch<Cols, 0>(static_cast<const Q6K*>(w), q, scratch, logits, s, rows);
    }
    if constexpr (Cols >= 5) {
        if (layout == Q6HeadLayout::Gguf)
            return launch<Cols, kVocab>(static_cast<const Q6K*>(w), q, scratch, logits, s);
    } else if (layout == Q6HeadLayout::StripedDraft) {
        return launch<Cols, kDraft>(static_cast<const uint8_t*>(w), q, scratch, logits, s);
    }
    launch<Cols, kVocab>(static_cast<const uint8_t*>(w), q, scratch, logits, s);
}

// The 6144-wide GDN and QSA outputs have six K blocks per warp.
// Pair consecutive steps of each warp so one vector load supplies
// the quantized inputs and another supplies their scales.
constexpr int kOutBlocks = kGate / 256;
struct OutputPair { int4 qs[32]; float4 ds[4]; };
static_assert(kOutBlocks == 6 * kWarps && sizeof(OutputPair) == 16 * sizeof(Q81));

__global__ void pack_output(const Q81* __restrict__ q, OutputPair* __restrict__ out, int cols) {
    const int tid = int(blockIdx.x) * 128 + int(threadIdx.x);
    const int pos = tid / 32, lane = tid % 32;
    const int step = pos / cols;
    const int k = (step / 4) * 8 + step % 4;
    const int i = (pos % cols) * kOutBlocks + k;
    const X a = activation(q, i, lane);
    const X b = activation(q, i + 4, lane);
    out[pos].qs[lane] = {a.a, a.b, b.a, b.b};
    if (lane % 8 == 0) out[pos].ds[lane / 8] = {a.da, a.db, b.da, b.db};
}

template<int Cols>
constexpr int kOutputRows = Cols <= 4 ? 1 : 2;

template<int Cols>
__global__ void __launch_bounds__(128, 3) output_rows(const Q6K* __restrict__ w,
        const OutputPair* __restrict__ x, float* __restrict__ y) {
    constexpr int Rows = kOutputRows<Cols>;
    const int v = int(threadIdx.x) / 32, lane = int(threadIdx.x) % 32;
    const int row = Rows * int(blockIdx.x);
    float acc[Rows][Cols] = {};
#pragma unroll 1
    for (int j = 0; j < 3; ++j) {
        const int k = v + j * 8;
        W a[Rows], b[Rows];
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const Q6K* r = w + (row + i) * kOutBlocks + k;
            a[i] = raw(r, lane);
            b[i] = raw(r + 4, lane);
        }
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const int pos = (4 * j + v) * Cols + c;
            const int4 q = x[pos].qs[lane];
            const float4 d = x[pos].ds[lane / 8];
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                acc[i][c] = dot(a[i], {q.x, q.y, d.x, d.y}, acc[i][c]);
                acc[i][c] = dot(b[i], {q.z, q.w, d.z, d.w}, acc[i][c]);
            }
        }
    }
    __shared__ float parts[3][Rows][Cols][32];
    if (v != 0) {
#pragma unroll
        for (int i = 0; i < Rows; ++i)
#pragma unroll
            for (int c = 0; c < Cols; ++c) parts[v - 1][i][c][lane] = acc[i][c];
    }
    __syncthreads();
    if (v != 0) return;
    // Match native_mmvq's ordered four-warp sum before the lane butterfly.
    constexpr int P = s26ts::pow2_ceil(Cols);
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        float sum[P] = {};
#pragma unroll
        for (int c = 0; c < Cols; ++c)
            sum[c] = ((acc[i][c] + parts[0][i][c][lane]) + parts[1][i][c][lane]) + parts[2][i][c][lane];
        const float val = s26ts::tsum<P>(sum, lane);
        const int c = s26ts::tsum_token<P>(lane);
        if (c < Cols && lane == s26ts::tsum_lane<P>(c)) y[c * kWidth + row + i] = val;
    }
}

// Raw GGUF IQ4_XS, with one 16-byte code group per 32 weights.
constexpr int kIqGroups = kWidth / 32, kIqRows = 2;
struct IQ4XS { half d; uint16_t hi; unsigned lo; uint2 qs[16]; };
struct IQ4Input { int4 a[kIqGroups], b[kIqGroups]; float d[kIqGroups]; };
static_assert(kBlocks == 10 && sizeof(IQ4XS) == 136 && sizeof(IQ4Input) == kIqGroups * sizeof(Q81));
static_assert(kGate % (kWarps * kIqRows) == 0 && kQkv % (kWarps * kIqRows) == 0 && kQuery % (kWarps * kIqRows) == 0);

// Change the Q8_1 byte order once so each pair of packed nibbles
// needs no deinterleave after the IQ4_NL lookup.
__global__ void iq4_pack(const Q81* __restrict__ q, IQ4Input* __restrict__ out, int cols) {
    const int idx = int(blockIdx.x) * 128 + int(threadIdx.x);
    if (idx >= cols * kIqGroups) return;
    IQ4Input& p = out[idx / kIqGroups];
    const int i = idx % kIqGroups;
    const auto& x = q[idx];
    int a[4], b[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] = __byte_perm(x.qs[j], x.qs[j + 4], 0x5140);
        b[j] = __byte_perm(x.qs[j], x.qs[j + 4], 0x7362);
    }
    p.a[i] = {a[0], a[1], a[2], a[3]};
    p.b[i] = {b[0], b[1], b[2], b[3]};
    p.d[i] = __low2float(x.ds);
}

__device__ __forceinline__ int iq4_dot(int4 a, int4 x, int sum) {
    sum = STRATA_DP4A(a.x, x.x, sum);
    sum = STRATA_DP4A(a.y, x.y, sum);
    sum = STRATA_DP4A(a.z, x.z, sum);
    return STRATA_DP4A(a.w, x.w, sum);
}

template<int Cols>
__global__ void __launch_bounds__(128, 3) iq4_project(const IQ4XS* __restrict__ w, const IQ4Input* __restrict__ x,
                                                     float* __restrict__ y) {
    constexpr int Rows = kIqRows;
    const int lane = int(threadIdx.x) % 32, j = lane % 8;
    const int row = (int(blockIdx.x) * kWarps + int(threadIdx.x) / 32) * Rows;
    const int stride = int(gridDim.x) * kWarps * Rows;
    constexpr int P = s26ts::pow2_ceil(Cols);
    float acc[Rows][P] = {};
    // The reference kernel has 80 active lanes. Fold its three warp
    // contributions in order, rounding each scaled product first.
#pragma unroll 1
    for (int v = 0; v < 3; ++v) {
        const int k = v * 32 + lane;
        if (k >= kIqGroups) break;
        int4 a[Rows], b[Rows];
        int ls[Rows];
        float d[Rows];
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const auto& block = w[(row + i) * kBlocks + k / 8];
            const uint2 u = block.qs[2 * j], z = block.qs[2 * j + 1];
            a[i] = {iq4_values(u.x), iq4_values(u.y), iq4_values(z.x), iq4_values(z.y)};
            b[i] = {iq4_values(u.x >> 16), iq4_values(u.y >> 16), iq4_values(z.x >> 16), iq4_values(z.y >> 16)};
            ls[i] = int(((block.lo >> (4 * j)) & 15) | (((block.hi >> (2 * j)) & 3) << 4)) - 32;
            d[i] = __half2float(block.d);
        }
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const int4 ax = x[c].a[k], bx = x[c].b[k];
            const float dx = x[c].d[k];
#pragma unroll
            for (int i = 0; i < Rows; ++i) {
                const int sum = iq4_dot(b[i], bx, iq4_dot(a[i], ax, 0));
                acc[i][c] += __fmul_rn(d[i] * dx, float(sum * ls[i]));
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        const float val = s26ts::tsum<P>(acc[i], lane);
        const int c = s26ts::tsum_token<P>(lane);
        if (c < Cols && lane == s26ts::tsum_lane<P>(c)) y[c * stride + row + i] = val;
    }
}

constexpr int kSharedGroups = 640 / 32;
struct IQ4NL { half d; uint16_t qs[8]; };
static_assert(sizeof(IQ4NL) == 18);

template<int Cols>
constexpr int kSharedRows = Cols <= 4 ? 1 : 2;

// The generic IQ4_NL kernel has 40 active lanes. Each half warp here
// folds the second warp's eight lanes first, then the XOR-16 partner.
// The remaining XOR-8 through XOR-1 steps stay within the half warp.
template<int Cols>
__global__ void __launch_bounds__(128, 3) shared_down(const IQ4NL* __restrict__ w, const Q81* __restrict__ x,
                                                     float* __restrict__ y) {
    constexpr int Rows = kSharedRows<Cols>, P = s26ts::pow2_ceil(Cols);
    const int lane = int(threadIdx.x) % 16, off = (lane & 1) * 2;
    const int row = (int(blockIdx.x) * 8 + int(threadIdx.x) / 16) * Rows;
    float acc[Rows][P] = {};
    constexpr int Unroll = Cols <= 4 ? 3 : 1;
#pragma unroll Unroll
    for (int v = 0; v < 3; ++v) {
        const int k = lane + (v == 0 ? 0 : v == 1 ? 32 : 16);
        if (k >= 2 * kSharedGroups) continue;
        int4 a[Rows];
        float d[Rows];
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            const auto& block = w[(row + i) * kSharedGroups + k / 2];
            const uint16_t* q = block.qs + off * 2;
            const int lo = iq4_values(q[0]), hi = iq4_values(q[1]);
            const int lm = iq4_values(q[2]), hm = iq4_values(q[3]);
            a[i] = make_int4(__byte_perm(lo, hi, 0x6420), __byte_perm(lo, hi, 0x7531),
                             __byte_perm(lm, hm, 0x6420), __byte_perm(lm, hm, 0x7531));
            d[i] = __half2float(block.d);
        }
#pragma unroll
        for (int c = 0; c < Cols; ++c) {
            const auto& b = x[c * kSharedGroups + k / 2];
            const int4 ax = {b.qs[off], b.qs[off + 4], b.qs[off + 1], b.qs[off + 5]};
            const float dx = __low2float(b.ds);
#pragma unroll
            for (int i = 0; i < Rows; ++i)
                acc[i][c] += __fmul_rn(d[i] * dx, float(iq4_dot(a[i], ax, 0)));
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        const float val = s26ts::tsum<P, 8>(acc[i], lane);
        const int c = s26ts::tsum_token<P>(lane * 2);
        if (c < Cols && lane * 2 == s26ts::tsum_lane<P>(c)) y[c * kWidth + row + i] = val;
    }
}

// All callers validate their width before packing. Instantiate only the
// widths the kernel and this build support, including scalar heads.
template<int First, class Launch>
void dispatch_columns(int ncols, Launch launch) {
    switch (ncols) {
#define COLS(N) case N: if constexpr (N >= First && N <= kWindowMaxT) launch(std::integral_constant<int, N>{}); break;
        COLS(1)  COLS(2)  COLS(3)  COLS(4)
        COLS(5)  COLS(6)  COLS(7)  COLS(8)
        COLS(9)  COLS(10) COLS(11) COLS(12)
        COLS(13) COLS(14) COLS(15) COLS(16)
#undef COLS
    }
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

}  // namespace

void q6_lookup::gather(const void* weights, const void* q8, const int* ids, float* logits, int cols,
                       const BatchSampleRow* rows, const int* any_bias, unsigned long long* counts, void* stream) {
    project_selected<<<dim3(keep / kWarps, cols), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(weights), static_cast<const Q81*>(q8), ids, logits, rows, any_bias, counts);
}

bool sm86_projection_supported(int device, int n_in) {
    if (n_in != kWidth) return false;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return major == 8 && minor == 6;
}

bool q6_head_supported(int device, int type, int n_in, int n_out) {
    return type == 14 && n_out == kVocab && !native_q6_k_packed_enabled() && sm86_projection_supported(device, n_in);
}

bool q6_head_stripe(void* weights, int device, int type, int n_in, int rows, Q6HeadLayout layout) {
    // The projection consumes ordinary contiguous Q8_1. Its fixed reduction
    // matches native MMVQ's exact mode only. Decide before the in-place rewrite.
    if (!weights || layout == Q6HeadLayout::Gguf || !native_mmvq_multi_exact() ||
        rows != (layout == Q6HeadLayout::StripedDraft ? kDraft : kVocab) ||
        !q6_head_supported(device, type, n_in, kVocab)) return false;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != device)
        throw std::runtime_error("Q6_K head: wrong device for stripe conversion");
    stripe<<<(rows + kTile - 1) / kTile, 256>>>(static_cast<uint8_t*>(weights), rows);
    auto status = cudaGetLastError();
    if (status == cudaSuccess) status = cudaStreamSynchronize(nullptr);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return true;
}

static void project_rows(const void* weights, const void* x_q8_1, void* scratch, float* logits, int rows,
                         int ncols, void* stream, Q6HeadLayout layout) {
    strata::dispatch::kernel(strata::dispatch::kDense, 20, 14, kWidth, rows, ncols);
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* q = static_cast<const Q81*>(x_q8_1);
    dispatch_columns<1>(ncols, [&](auto width) {
        constexpr int N = decltype(width)::value;
        dispatch_rows<N>(weights, q, scratch, logits, s, layout, rows);
    });
}

bool q6_mixer(int type, const void* weights, const void* x_q8_1, void* scratch, float* out,
              int rows, int ncols, void* stream) {
    if (type != 14 || (rows != kGate && rows != kQkv && rows != kQuery) || ncols < 2 || ncols > kWindowMaxT ||
        (ncols == 3 && rows != kQuery) || !native_mmvq_multi_exact()) return false;
    project_rows(weights, x_q8_1, scratch, out, rows, ncols, stream, Q6HeadLayout::Gguf);
    return true;
}

bool iq4_mixer(int type, const void* weights, const void* x_q8_1, void* scratch, float* out,
               int rows, int ncols, void* stream) {
    if (type != 23 || (rows != kGate && rows != kQkv && rows != kQuery) || ncols < 2 || ncols > kWindowMaxT ||
        !native_mmvq_multi_exact()) return false;
    // The generic reader needs only four-byte alignment.
    if (reinterpret_cast<uintptr_t>(weights) % alignof(IQ4XS) ||
        reinterpret_cast<uintptr_t>(scratch) % alignof(IQ4Input)) return false;
    strata::dispatch::kernel(strata::dispatch::kDense, 20, type, kWidth, rows, ncols);
    const auto s = static_cast<cudaStream_t>(stream);
    auto* x = static_cast<IQ4Input*>(scratch);
    const auto* w = static_cast<const IQ4XS*>(weights);
    iq4_pack<<<(kIqGroups * ncols + 127) / 128, 128, 0, s>>>(static_cast<const Q81*>(x_q8_1), x, ncols);
    dispatch_columns<2>(ncols, [&](auto width) {
        constexpr int N = decltype(width)::value;
        iq4_project<N><<<rows / (kWarps * kIqRows), 128, 0, s>>>(w, x, out);
    });
    return true;
}

bool iq4_shared_down(int type, const void* weights, const void* x_q8_1, float* out, int n_in, int n_out,
                     int ncols, void* stream) {
    if (type != 20 || n_in != 640 || n_out != kWidth || ncols < 1 || ncols > kWindowMaxT ||
        !native_mmvq_multi_exact()) return false;
    strata::dispatch::kernel(strata::dispatch::kDense, 20, type, n_in, n_out, ncols);
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* w = static_cast<const IQ4NL*>(weights);
    const auto* x = static_cast<const Q81*>(x_q8_1);
    dispatch_columns<1>(ncols, [&](auto width) {
        constexpr int N = decltype(width)::value;
        shared_down<N><<<kWidth / (8 * kSharedRows<N>), 128, 0, s>>>(w, x, out);
    });
    return true;
}

bool q6_output(int type, const void* weights, const void* x_q8_1, void* scratch, float* out,
               int ncols, void* stream) {
    if (type != 14 || ncols < 2 || ncols > kWindowMaxT || !native_mmvq_multi_exact()) return false;
    strata::dispatch::kernel(strata::dispatch::kDense, 20, 14, kGate, kWidth, ncols);
    const auto s = static_cast<cudaStream_t>(stream);
    auto* x = static_cast<OutputPair*>(scratch);
    const auto* w = static_cast<const Q6K*>(weights);
    pack_output<<<3 * ncols, 128, 0, s>>>(static_cast<const Q81*>(x_q8_1), x, ncols);
    dispatch_columns<2>(ncols, [&](auto width) {
        constexpr int N = decltype(width)::value;
        output_rows<N><<<kWidth / kOutputRows<N>, 128, 0, s>>>(w, x, out);
    });
    return true;
}

void q6_head(const void* weights, const void* x_q8_1, void* scratch, float* logits, int ncols,
             void* stream, Q6HeadLayout layout) {
    const bool draft = layout == Q6HeadLayout::StripedDraft;
    if (ncols < (layout == Q6HeadLayout::Gguf ? 5 : 1) || ncols > (draft ? 4 : kWindowMaxT))
        throw std::invalid_argument("Q6_K head: unsupported window");
    project_rows(weights, x_q8_1, scratch, logits, draft ? kDraft : kVocab, ncols, stream, layout);
}

}  // namespace strata::kernels
