// Online estimates of the final margin in each routed FFN's input space.
#include "strata/kernels/exit_learner.hpp"
#include "strata/kernels/q6_lookup.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <chrono>
#include <cstdio>
#include <future>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <cstdlib>
#ifndef _WIN32
#include "strata/core/exit_checkpoint.hpp"
#endif

#include "strata/kernels/exit_layout.hpp"
#include "exit_response.cuh"

namespace strata::kernels::exit_learner {
namespace {
constexpr int Threads = 256, Chunks = 64;
constexpr float Cut = 6.f;

// Only Parameters is saved. Each ticket belongs to one pending slot+row.
// Multiple pipeline groups may await different MTP verdicts at once.
struct Ticket {
    half x[Depths][Width];
    float predicted[Depths];
    int mask;
};
struct Pair { float a, b; };
struct Scratch {
    int skip[Depths][MaxRows];
    Pair partial[MaxRows][Chunks];
};
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
__device__ int ticket(const int* slots, const int* begin, int t) {
    return slots[t] * MaxRows + t - begin[t];
}
__device__ float sum(float x) {
    __shared__ float scratch[Threads / 32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(~0u, x, i);
    if (!lane) scratch[warp] = x;
    __syncthreads();
    x = lane < Threads / 32 ? scratch[lane] : 0.f;
    __syncthreads();
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(~0u, x, i);
    return x;
}

__global__ void decide_kernel(const Test* model, int l, const float* input, Ticket* tickets,
                              const int* slots, const int* begin, int* skip) {
    const int t = blockIdx.x;
    auto& row = tickets[ticket(slots, begin, t)];
    float norm = 0, dot = 0;
    const auto* x = input + t * Width;
    for (int d = threadIdx.x; d < Width; d += Threads) {
        float u = x[d];
        dot = fmaf(u, model->w[d], dot);
        norm = fmaf(u, u, norm);
    }
    float inv = rsqrtf(sum(norm) + 1.e-12f);
    float forecast = fmaf(sum(dot), inv, model->bias);
    for (int d = threadIdx.x; d < Width; d += Threads)
        row.x[l][d] = __float2half_rn(x[d] * inv);
    if (!threadIdx.x) {
        row.predicted[l] = forecast;
        skip[t] = isfinite(forecast) && forecast > Cut;
    }
}

// Two greatest scores including ties. No token identities are retained.
__device__ Pair add(Pair p, float x) {
    return {fmaxf(p.a, x), fmaxf(p.b, fminf(p.a, x))};
}
__device__ Pair warp_pair(Pair p) {
    for (int i = 16; i; i /= 2) {
        float a = __shfl_xor_sync(~0u, p.a, i);
        float b = __shfl_xor_sync(~0u, p.b, i);
        p = add(add(p, a), b);
    }
    return p;
}
__global__ void leaders(const float* scores, Scratch* s) {
    __shared__ Pair top[Threads/32];
    const int t = blockIdx.y;
    Pair p{-INFINITY, -INFINITY};
    for (int j = blockIdx.x * Threads + threadIdx.x; j < q6_lookup::vocab; j += Threads * Chunks)
        p = add(p, scores[t * q6_lookup::vocab + j]);
    p = warp_pair(p);
    if (!(threadIdx.x % 32)) top[threadIdx.x / 32] = p;
    __syncthreads();
    if (threadIdx.x < 32) {
        p = warp_pair(threadIdx.x < Threads / 32 ? top[threadIdx.x] : Pair{-INFINITY, -INFINITY});
        if (!threadIdx.x) s->partial[t][blockIdx.x] = p;
    }
}

__global__ void record(Scratch* s, Ticket* tickets, const int* slots, const int* begin,
                       float* margins, int layers, bool covered) {
    const int t = blockIdx.x, i = ticket(slots, begin, t);
    if (margins) {
        Pair p = s->partial[t][threadIdx.x], q = s->partial[t][threadIdx.x + 32];
        p = warp_pair(add(add(p, q.a), q.b));
        if (!threadIdx.x) margins[i] = p.b > -3.e30f ? p.a - p.b : -1.f;
    }
    if (!threadIdx.x) {
        int mask = 0;
        if (covered)
            for (int l = 0; l < layers; ++l) mask |= s->skip[l][t] << l;
        tickets[i].mask = covered ? mask : -1;
    }
}

// Only the accepted prefix of each indexed run trains the margin tests.
// The last stage's raw margin came back with the speculative verdict.
// One CTA reads the host mailbox once, irrespective of the layer count.
__global__ void grade(Statistics* stats, const Ticket* tickets, const int* slots, const int* begin,
                      const int* verdict, int stride, int n, int layers, const float* margins, float* labels) {
    const int t = threadIdx.x;
    if (t >= n) return;
    int i = ticket(slots, begin, t), mask = tickets[i].mask;
    int len = verdict[slots[t] * stride], offset = t - begin[t];
    float y = margins[i];
    bool keep = offset < len && mask >= 0 && isfinite(y) && y >= 0;
    labels[t] = keep ? y : -1.f;
    if (mask < 0) return;
    if (offset) atomicAdd(&stats->proposed, 1ull);
    if (offset && offset < len) atomicAdd(&stats->accepted, 1ull);
    if (!keep) return;
    atomicAdd(&stats->rows, 1ull);
    atomicAdd(&stats->histogram[__popc(mask)], 1ull);
    for (int j = 0; j < layers; ++j) {
        if ((mask >> j) & 1) atomicAdd(&stats->layer[j], 1ull);
        if (((mask >> j) & 3) == 3) atomicAdd(&stats->adjacent[j], 1ull);
    }
}

// Mini-batch normalized LMS on features [unit(x), 1/4]. A per-layer
// prediction is made before routing. The error is only available at commit.
// The intercept has 1/16 the update power of the direction features.
__global__ void fit(Test* tests, const Ticket* tickets, const int* slots,
                    const int* begin, int n, const float* labels) {
    const int d = blockIdx.x * Threads + threadIdx.x, l = blockIdx.y;
    float grad = 0, bias = 0;
    int count = 0;
    for (int t = 0; t < n; ++t) {
        if (labels[t] < 0) continue;
        const auto& row = tickets[ticket(slots, begin, t)];
        float error = labels[t] - row.predicted[l];
        if (!isfinite(error)) continue;
        grad = fmaf(error, __half2float(row.x[l][d]), grad);
        bias += error;
        ++count;
    }
    if (!count) return;
    const float rate = .5f / (1.0625f * count);
    tests[l].w[d] += rate * grad;
    if (!d) tests[l].bias += rate * bias / 16.f;
}
}  // namespace

struct Learner {
    int first, layers;
    uint64_t model;
    std::string path;
    Parameters *p = nullptr, *snapshot = nullptr;
    Scratch* scratch = nullptr;
    Ticket* pending = nullptr;
    float *host = nullptr, *mail = nullptr, *labels = nullptr;
    cudaEvent_t copied = nullptr;
    std::future<void> writer;
    int since = 0;
    bool copying = false;
    ~Learner() {
        if (writer.valid()) writer.wait();
        if (copied) cudaEventDestroy(copied);
        if (p) cudaFree(p);
        if (scratch) cudaFree(scratch);
        if (pending) cudaFree(pending);
        if (labels) cudaFree(labels);
        if (host) cudaFreeHost(host);
        if (snapshot) cudaFreeHost(snapshot);
    }
};
namespace {
void save(Learner* a) {
#ifndef _WIN32
    core::exit_checkpoint::save(a->path, a->model, a->snapshot, sizeof(Parameters));
    const auto& b = a->snapshot->stats;
    std::string skips, pairs;
    for (int i = 0; i < a->layers; ++i) {
        skips += (i ? "," : "") + std::to_string(b.layer[i]);
        if (i + 1 < a->layers) pairs += (i ? "," : "") + std::to_string(b.adjacent[i]);
    }
    std::fprintf(stderr, "strata exits: saved %d..%d kept=%llu multi=%llu extra_rows=%llu/%llu skips=%s pairs=%s\n",
                 a->first, a->first + a->layers - 1, b.rows, b.rows - b.histogram[0] - b.histogram[1],
                 b.accepted, b.proposed, skips.c_str(), pairs.c_str());
#endif
}
} // namespace

Learner* create(const char* path, uint64_t model, int slots, int first, int end, void* stream) {
#ifdef _WIN32
    throw std::runtime_error("routed exit checkpoints require a POSIX host");
#else
    if (slots < 1 || first < 0 || end > 48 || end <= first || end - first > Depths)
        throw std::invalid_argument("unsupported routed exit stage");
    // Verify pack identity along with the gate calibration and partition.
    const char* file = std::getenv("STRATA_Q6_LOOKUP");
    q6_lookup::Header header;
    if (!file || !std::ifstream(file, std::ios::binary).read(reinterpret_cast<char*>(&header), sizeof(header)))
        throw std::runtime_error("cannot identify target pack");
    auto a = std::make_unique<Learner>();
    a->first = first;
    a->layers = end - first;
    a->path = std::string(path) + "." + std::to_string(first) + "-" + std::to_string(end - 1);
    a->model = checkpoint_key(model, header, first, end);
    check(cudaMallocHost(&a->snapshot, sizeof(Parameters)));
    std::memset(a->snapshot, 0, sizeof(Parameters));
    const bool restored = core::exit_checkpoint::load(a->path, a->model, a->snapshot, sizeof(Parameters));
    check(cudaMalloc(&a->p, sizeof(Parameters)));
    check(cudaMalloc(&a->scratch, sizeof(Scratch)));
    check(cudaMalloc(&a->pending, sizeof(Ticket) * slots * MaxRows));
    check(cudaMalloc(&a->labels, sizeof(float) * MaxRows));
    check(cudaHostAlloc(&a->host, sizeof(float) * slots * MaxRows, cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&a->mail, a->host, 0));
    check(cudaEventCreateWithFlags(&a->copied, cudaEventDisableTiming));
    auto s = static_cast<cudaStream_t>(stream);
    check(cudaMemcpyAsync(a->p, a->snapshot, sizeof(Parameters), cudaMemcpyHostToDevice, s));
    check(cudaStreamSynchronize(s));
    if (!restored) save(a.get());
    std::fprintf(stderr, "strata exits: active %d..%d %s kept=%llu\n", first, end-1,
                 restored ? "restored" : "new", a->snapshot->stats.rows);
    return a.release();
#endif
}

void destroy(Learner* a) {
    if (!a) return;
    if (a->writer.valid()) a->writer.wait();
    try {
        if (a->copying) check(cudaEventSynchronize(a->copied));
        check(cudaMemcpy(a->snapshot, a->p, sizeof(Parameters), cudaMemcpyDeviceToHost));
        save(a);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata exits: final checkpoint: %s\n", e.what());
    }
    delete a;
}

const int* decide(Learner* a, int layer, const float* x, const int* slots,
                  const int* begin, int n, void* stream) {
    int l = layer - a->first;
    auto* skip = a->scratch->skip[l];
    decide_kernel<<<n,Threads,0,static_cast<cudaStream_t>(stream)>>>(
        &a->p->test[l], l, x, a->pending, slots, begin, skip);
    return skip;
}

void replace(Learner* a, int layer, const float* x, float* parts, const float* weights, int n, void* stream) {
    int l = layer - a->first;
    respond(a->p->response + l, x, parts, weights, a->scratch->skip[l], n, static_cast<cudaStream_t>(stream));
}

void settle(Learner* a, const float* logits, const int* slots, const int* begin,
            int n, void* stream, bool covered) {
    auto s = static_cast<cudaStream_t>(stream);
    if (logits) leaders<<<dim3(Chunks,n),Threads,0,s>>>(logits, a->scratch);
    record<<<n,32,0,s>>>(a->scratch, a->pending, slots, begin, logits ? a->mail : nullptr, a->layers, covered);
}

// Host-side verdict. The last stage has completed its save graph. All
// stages address the same slot and within-slot ordinal, even for merged
// final windows. Only the next launch of this slot reuses its mailbox.
void relay(Learner* a, const Learner* last, const int* slots, int n) {
    if (a == last) return;
    for (int t = 0, first = 0; t < n; ++t) {
        if (t && slots[t] != slots[t-1]) first = t;
        int i = slots[t] * MaxRows + t - first;
        a->host[i] = last->host[i];
    }
}

void commit(Learner* a, const int* slots, const int* begin, const int* verdict, int stride, int n, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    grade<<<1,32,0,s>>>(&a->p->stats, a->pending, slots, begin, verdict, stride,
                          n, a->layers, a->mail, a->labels);
    fit<<<dim3(Width/Threads,a->layers),Threads,0,s>>>(a->p->test,a->pending,slots,begin,n,a->labels);
}

// Poll without waiting on the serving stream or filesystem. One in-flight
// snapshot per device. A slow writer postpones a save, never an inference.
void checkpoint(Learner* a, int n, void* stream) {
    a->since += n;
    try {
        if (a->writer.valid()) {
            if (a->writer.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
            a->writer.get();
        }
        if (a->copying) {
            auto e = cudaEventQuery(a->copied);
            if (e == cudaErrorNotReady) return;
            check(e);
            a->copying = false;
            a->writer = std::async(std::launch::async, save, a);
        } else if (a->since >= 2048 || (!a->snapshot->stats.rows && a->since >= 128)) {
            auto s = static_cast<cudaStream_t>(stream);
            check(cudaMemcpyAsync(a->snapshot, a->p, sizeof(Parameters), cudaMemcpyDeviceToHost, s));
            check(cudaEventRecord(a->copied, s));
            a->since = 0;
            a->copying = true;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata exits: checkpoint: %s\n", e.what());
    }
}

}  // namespace strata::kernels::exit_learner
