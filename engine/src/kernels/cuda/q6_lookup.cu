// Approximate vocabulary screening for the target verifier. No model layer,
// cache write, draft projection or sampling step is bypassed.
#include "strata/kernels/q6_lookup.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace strata::kernels::q6_lookup {
namespace {
using U = unsigned;
constexpr int V = vocab, D = rank, Tile = 512;
static_assert(V % Tile == 0 && width % 256 == 0 && D == 1024);
constexpr size_t blas_bytes = 4 << 20;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void check(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("Q6 lookup GEMM failed");
}

__global__ void center(const unsigned char* q, const float* base, half* x) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const auto* block = q + (i / 32) * 36;
    const float d = __half2float(*reinterpret_cast<const half*>(block));
    const int value = reinterpret_cast<const signed char*>(block + 4)[i % 32];
    x[i] = __float2half_rn(d * value - base[i % width]);
}

// For B > 1 a CTA contracts two queries at a time. Adjacent CTAs process
// different pairs against the same output rows to encourage L2 reuse.
__device__ float add(float a, float b) { return a + b; }
__device__ float2 add(float2 a, float2 b) { return make_float2(a.x+b.x,a.y+b.y); }
template<class T> constexpr int pairs = sizeof(T) / sizeof(float);

// Compute all 16 signed partial dots for each four consecutive activation values.
// A byte of signs indexes two adjacent tables of 16 values each.
template<class T>
__global__ void build(const float* __restrict__ x, T* __restrict__ table) {
    constexpr int L = 4096;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int group = i >> 4;
    x += blockIdx.y * pairs<T> * D + group * 4;
    float a = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const bool pos = (i >> j) & 1;
        a += pos ? x[j] : -x[j];
        if constexpr (pairs<T> == 2) b += pos ? x[D+j] : -x[D+j];
    }
    if constexpr (pairs<T> == 2) table[blockIdx.y*L+i] = make_float2(a,b);
    else table[blockIdx.y*L+i] = a;
}

// Prepack static codes as [8, V, 16 bytes] for contiguous uint4 loads.
// Each 16-entry lookup fits in distinct shared-memory banks.
template<bool Residual, class T>
__global__ void __launch_bounds__(Tile, 2)
contract(const uint4* __restrict__ codes, const float2* __restrict__ row,
         const T* __restrict__ table, float* __restrict__ out) {
    __shared__ T lut[4096];
    const int r = blockIdx.y * Tile + threadIdx.x;
    const int p = blockIdx.x;
    constexpr int L = 4096, PerWord = 8;
    table += p * L;
    T acc[8] = {};
#pragma unroll
    for (int j = 0; j < L / Tile; ++j) {
        const int i = j * Tile + threadIdx.x;
        lut[i] = table[i];
    }
    __syncthreads();
#pragma unroll 1
    for (int tile = 0; tile < 8; ++tile) {
        const uint4 code = codes[tile*V + r];
        const U words[] = {code.x, code.y, code.z, code.w};
#pragma unroll
        for (int j = 0; j < 4*PerWord; ++j) {
            const U bits = (words[j/PerWord] >> (4*(j%PerWord))) & 15u;
            const int offset = tile*512;
            acc[j&7] = add(acc[j&7], lut[offset + (j<<4) + bits]);
        }
    }
#pragma unroll
    for (int i = 4; i; i >>= 1) {
#pragma unroll
        for (int j = 0; j < i; ++j) acc[j] = add(acc[j], acc[j+i]);
    }
    const float2 m = row[r];
    out += p * pairs<T> * V + r;
    if constexpr (pairs<T> == 2) {
        out[0] = (Residual ? out[0] : 0.0f) + fmaf(m.x,acc[0].x,m.y);
        out[V] = (Residual ? out[V] : 0.0f) + fmaf(m.x,acc[0].y,m.y);
    } else out[0] = (Residual ? out[0] : 0.0f) + fmaf(m.x,acc[0],m.y);
}

// Exact selection on the computed FP32 scores. Ascending ID breaks ties.
// Three radix passes determine the threshold. Count and scatter produce K IDs
// in ascending row order for a native gather, without sorting the vocabulary.
constexpr int Threads = 256, Chunks = (V+4*Threads-1)/(4*Threads);
static_assert(Chunks <= Threads);
struct Rank { U prefix, need; };
struct Scratch { U hist[2048]; Rank rank; uint2 counts[Chunks]; };

__device__ U key(float x) {
    const U u = x == 0 ? 0u : __float_as_uint(x);
    return u ^ (u >> 31 ? ~0u : 0x80000000u);
}

// One 256-thread exclusive scan. The end barrier permits consecutive scans.
__device__ U scan(U x) {
    __shared__ U sums[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    U a = x;
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const U y = __shfl_up_sync(0xffffffffu, a, h);
        if (lane >= h) a += y;
    }
    if (lane == 31) sums[warp] = a;
    __syncthreads();
    U before = a-x;
#pragma unroll
    for (int i = 0; i < 7; ++i) if (i < warp) before += sums[i];
    __syncthreads();
    return before;
}

template<int Shift, int Bits>
__global__ void histogram(const float* scores, Scratch* scratch) {
    constexpr int N = 1 << Bits;
    __shared__ U h[N];
    const int t = threadIdx.x;
    Scratch& s = scratch[blockIdx.y];
    const U prefix = Shift == 21 ? 0u : s.rank.prefix;
    constexpr U mask = U(0xffffffffull << (Shift+Bits));
    for (int i = t; i < N; i += Threads) h[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x*Threads+t; i < V; i += gridDim.x*Threads) {
        const U u = key(scores[blockIdx.y*V+i]);
        if ((u & mask) == prefix) atomicAdd(h+((u>>Shift)&(N-1)),1u);
    }
    __syncthreads();
    for (int i = t; i < N; i += Threads)
        if (h[i]) atomicAdd(s.hist+i,h[i]);
}

template<int Shift, int Bits>
__global__ void threshold(Scratch* scratch, U k) {
    constexpr int N = 1 << Bits, Per = N / Threads;
    Scratch& s = scratch[blockIdx.x];
    const Rank previous = Shift == 21 ? Rank{0,k} : s.rank;
    const int start = N-1-threadIdx.x*Per;
    U total = 0, count[Per];
#pragma unroll
    for (int i = 0; i < Per; ++i) {
        total += count[i] = s.hist[start-i];
        s.hist[start-i] = 0;
    }
    const U before = scan(total);
    U need = previous.need - before;
    if (before >= previous.need || need > total) return;
    for (int i = 0; i < Per; ++i) {
        if (need <= count[i]) {
            s.rank = Rank{previous.prefix | (U(start-i)<<Shift),need};
            return;
        }
        need -= count[i];
    }
}

template<bool Write>
__global__ void compact(const float* scores, Scratch* scratch, int* ids, int k) {
    const int r = 4*(blockIdx.x*Threads+threadIdx.x);
    Scratch& s = scratch[blockIdx.y];
    const Rank cutoff = s.rank;
    U gt = 0, eq = 0;
    if (r < V) {
        const float4 f = reinterpret_cast<const float4*>(scores+blockIdx.y*V)[r/4];
        const float v[] = {f.x,f.y,f.z,f.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const U u = key(v[i]);
            gt |= U(u > cutoff.prefix) << i;
            eq |= U(u == cutoff.prefix) << i;
        }
    }
    // Packed counts cannot carry across halves within a 1024-row block.
    const U count = __popc(gt) + (__popc(eq)<<16);
    const U before = scan(count);
    if constexpr (!Write) {
        if (threadIdx.x == Threads-1) {
            const U n = before + count;
            s.counts[blockIdx.x] = make_uint2(n&65535u,n>>16);
        }
    } else {
        const uint2 base = s.counts[blockIdx.x];
        U higher = base.x + (before&65535u), equal = base.y + (before>>16);
        equal = equal < cutoff.need ? equal : cutoff.need;
        ids += blockIdx.y*k;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((gt >> i)&1) ids[higher++ + equal] = r+i;
            if (((eq >> i)&1) && equal < cutoff.need) ids[higher + equal++] = r+i;
        }
    }
}

__global__ void offsets(Scratch* scratch) {
    const int i = threadIdx.x;
    uint2* a = scratch[blockIdx.x].counts;
    const uint2 n = i < Chunks ? a[i] : make_uint2(0,0);
    const U x = scan(n.x);
    const U y = scan(n.y);
    if (i < Chunks) a[i] = make_uint2(x,y);
}

// Histograms are zeroed once before the first call. Each threshold clears
// every bin consumed, including on the last pass, so graph replay is reusable.
void topk(cudaStream_t st, int b, int k, const float* scores, Scratch* s, int* ids) {
    const dim3 grid(128,b);
    histogram<21,11><<<grid,Threads,0,st>>>(scores,s);
    threshold<21,11><<<b,Threads,0,st>>>(s,k);
    histogram<10,11><<<grid,Threads,0,st>>>(scores,s);
    threshold<10,11><<<b,Threads,0,st>>>(s,k);
    histogram<0,10><<<grid,Threads,0,st>>>(scores,s);
    threshold<0,10><<<b,Threads,0,st>>>(s,k);
    compact<false><<<dim3(Chunks,b),Threads,0,st>>>(scores,s,ids,k);
    offsets<<<b,Threads,0,st>>>(s);
    compact<true><<<dim3(Chunks,b),Threads,0,st>>>(scores,s,ids,k);
}

// A finite floor is required by the verifier's nonfinite check. Normal
// sampling (including rejection sampling) still consumes dense vocabulary rows.
__global__ void clear_logits(float* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = -3.e30f;
}

struct Storage {
    alignas(256) unsigned char blas[blas_bytes];
    half centered[kWindowMaxT * width];
    float projected[kWindowMaxT * rank];
    float table[kWindowMaxT * 4096];
    Scratch work[kWindowMaxT];
    int ids[kWindowMaxT * keep];
    int bias;
    unsigned long long counts[2];
};
}  // namespace

struct Workspace {
    Storage* d = nullptr;
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    bool biased = false;
    bool reported = false;
    unsigned report_step = 0;

    ~Workspace() {
        if (handle) cublasDestroy(handle);
        if (d) cudaFree(d);
    }

    void bind(cudaStream_t s) {
        check(cublasSetStream(handle, s));
        // Setting a cuBLAS stream resets its workspace. Restore it before capture.
        check(cublasSetWorkspace(handle, d->blas, blas_bytes));
        stream = s;
    }
};

void* upload(const char* path, const void* raw_head) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    Header expected, h;
    if (f.tellg() != std::streamoff(sizeof(h) + payload_bytes) ||
        !f.seekg(0).read(reinterpret_cast<char*>(&h), sizeof(h)) ||
        std::memcmp(h.magic, expected.magic, sizeof(h.magic)))
        throw std::runtime_error("invalid Q6 lookup file");
    if (h.weights != fingerprint(raw_head, raw_bytes))
        throw std::runtime_error("Q6 lookup belongs to a different output.weight");
    std::vector<char> data(payload_bytes);
    if (!f.read(data.data(), data.size()) || h.payload != fingerprint(data.data(), data.size()))
        throw std::runtime_error("Q6 lookup payload mismatch");
    void* pack = nullptr;
    check(cudaMalloc(&pack, payload_bytes));
    const auto status = cudaMemcpy(pack, data.data(), data.size(), cudaMemcpyHostToDevice);
    if (status != cudaSuccess) { cudaFree(pack); check(status); }
    std::fprintf(stderr, "strata head: Q6 lookup %016llx, %zu bytes, approximate %d/%d\n",
                 (unsigned long long)h.payload, payload_bytes, keep, vocab);
    return pack;
}

Workspace* create(void* stream) {
    auto w = std::make_unique<Workspace>();
    check(cudaMalloc(&w->d, sizeof(Storage)));
    check(cudaMemsetAsync(w->d, 0, sizeof(Storage), static_cast<cudaStream_t>(stream)));
    check(cublasCreate(&w->handle));
    w->bind(static_cast<cudaStream_t>(stream));
    return w.release();
}

void destroy(Workspace* w) { delete w; }

void set_bias(Workspace* w, bool any, void* stream) {
    if (w->biased == any) return;
    check(cudaMemsetAsync(&w->d->bias, any ? 1 : 0, sizeof(int), static_cast<cudaStream_t>(stream)));
    w->biased = any;
}

// Called after an existing window sync. Distinguish graph capture
// from actual execution, without recording tokens or synchronizing every step.
void report(Workspace* w, int device) {
    // If all early requests are biased, poll only on powers of two.
    if (w->reported) return;
    const auto step = ++w->report_step;
    if (step & (step - 1)) return;
    unsigned long long counts[2] = {};
    if (cudaMemcpy(counts, w->d->counts, sizeof(counts), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    if (!counts[0] && !counts[1]) return;
    std::fprintf(stderr, "strata verify: CUDA%d Q6 lookup executed, screened %llu rows, dense %llu rows\n",
                 device, counts[0], counts[1]);
    w->reported = counts[0] > 0;
}

template<bool Residual>
static void plane(Workspace& w, const unsigned char* data, int b, float* scores) {
    const auto* map = reinterpret_cast<const half*>(data);
    const auto* codes = reinterpret_cast<const uint4*>(data + transform_bytes);
    const auto* rows = reinterpret_cast<const float2*>(data + transform_bytes + sign_bytes);
    const float one = 1, zero = 0;
    auto& d = *w.d;
    check(cublasGemmEx(w.handle, CUBLAS_OP_N, CUBLAS_OP_N, rank, b, width,
                       &one, map, CUDA_R_16F, rank, d.centered, CUDA_R_16F, width,
                       &zero, d.projected, CUDA_R_32F, rank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    if (b >= 2) {
        auto* tables = reinterpret_cast<float2*>(d.table);
        build<<<dim3(16,b/2),256,0,w.stream>>>(d.projected, tables);
        contract<Residual><<<dim3(b/2,V/Tile),Tile,0,w.stream>>>(codes, rows, tables, scores);
    }
    if (b & 1) {
        const int tail = b - 1;
        build<<<16,256,0,w.stream>>>(d.projected + tail * rank, d.table);
        contract<Residual><<<dim3(1,V/Tile),Tile,0,w.stream>>>(codes, rows, d.table, scores + tail * V);
    }
}

void run(Workspace* w, const void* pack, const void* weights, const void* q8, float* logits,
         int cols, const BatchSampleRow* rows, void* stream) {
    if (cols < 1 || cols > kWindowMaxT) throw std::invalid_argument("Q6 lookup window size");
    const auto s = static_cast<cudaStream_t>(stream);
    if (s != w->stream) w->bind(s);
    auto& d = *w->d;
    center<<<cols * width / 256,256,0,s>>>(static_cast<const unsigned char*>(q8),
                                        static_cast<const float*>(pack), d.centered);
    const auto* data = static_cast<const unsigned char*>(pack) + width * sizeof(float);
    // Use the verifier's output buffer for the estimates. Only freshly
    // computed native logits ever reach the sampler.
    plane<false>(*w, data, cols, logits);
    plane<true>(*w, data + plane_bytes, cols, logits);
    topk(s, cols, keep, logits, d.work, d.ids);
    clear_logits<<<(cols * V + 255) / 256,256,0,s>>>(logits, cols * V);
    gather(weights, q8, d.ids, logits, cols, rows, &d.bias, d.counts, stream);
}

}  // namespace strata::kernels::q6_lookup
