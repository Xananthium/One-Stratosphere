// Learn each layer's skip probability from its own pre-update reconstruction error.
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
constexpr int Threads = 256;

// Only Parameters is saved. Each ticket belongs to one pending slot+row.
// Multiple pipeline groups may await different MTP verdicts at once.
struct Ticket {
    half x[Depths][Width];
    float predicted[Depths];
    float2 observation[Depths];
    int mask;
};
struct Scratch {
    int skip[Depths][MaxRows], eligible[MaxRows];
    Evidence evidence[Depths];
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

// A single stochastic policy, decorrelated across layers even if their
// inputs coincide. Uses no sampler RNG state. A draw below the learned
// probability omits all routed experts for precisely this row and layer.
__device__ float draw(Count rows, int layer, int slot_row) {
    unsigned x = unsigned(rows) ^ (unsigned(rows >> 32) * 0x85ebca6bu);
    x ^= unsigned(layer + 1) * 0x9e3779b9u ^ unsigned(slot_row + 1) * 0xc2b2ae35u;
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return float((x ^ (x >> 16)) >> 8) * 0x1p-24f;
}

__global__ void decide_kernel(const Parameters* params, int l, int layer, const float* input,
                              Ticket* tickets, const int* slots, const int* begin, int* skip) {
    const auto* model = &params->test[l];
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
        skip[t] = isfinite(forecast) && forecast > draw(params->stats.rows, layer, ticket(slots, begin, t));
    }
}

// One warp per row and layer. A score of zero means predicting this
// contribution cost as much squared error as a typical full routed write.
// Save compact evidence before the next pipeline group reuses the scratch.
__global__ void record(const Scratch* s, Ticket* tickets, const Test* tests, const int* slots,
                       const int* begin, int layers, bool covered) {
    const int t = blockIdx.x, l = blockIdx.y, lane = threadIdx.x;
    auto& row = tickets[ticket(slots, begin, t)];
    if (!l && !lane) {
        int mask = 0;
        if (covered)
            for (int j = 0; j < layers; ++j) mask |= s->skip[j][t] << j;
        row.mask = covered ? mask : -1;
    }
    if (!covered || s->skip[l][t]) return;
    float power = 0.f, loss = 0.f;
    for (int i = lane; i < Warps; i += 32) {
        float2 e = s->evidence[l].partial[t][i];
        power += e.x;
        loss += e.y;
    }
    for (int j = 16; j; j >>= 1) {
        power += __shfl_down_sync(~0u, power, j);
        loss += __shfl_down_sync(~0u, loss, j);
    }
    if (!lane) {
        const double energy = tests[l].energy;
        const float quality = energy > 0. ? float((energy - loss) / (energy + loss)) : 0.f;
        row.observation[l] = make_float2(isfinite(loss) ? power : -1.f, quality);
    }
}

// Only the accepted prefix trains the action predictor. Substituted rows
// have no observed error and are excluded from that layer's gradient.
__global__ void grade(Statistics* stats, const Ticket* tickets, const int* slots, const int* begin,
                      const int* verdict, int stride, int n, int layers, int* eligible) {
    const int t = threadIdx.x;
    if (t >= n) return;
    int i = ticket(slots, begin, t), mask = tickets[i].mask;
    int len = verdict[slots[t] * stride], offset = t - begin[t];
    bool keep = offset < len && mask >= 0;
    eligible[t] = keep ? mask : -1;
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

// Mini-batch normalized LMS on features [unit(x), 1/4]. The intercept
// has 1/16 the update power of the direction features.
__global__ void fit(Test* tests, const Ticket* tickets, const int* slots,
                    const int* begin, int n, const int* eligible) {
    const int d = blockIdx.x * Threads + threadIdx.x, l = blockIdx.y;
    float grad = 0, bias = 0;
    double energy = 0.;
    int count = 0;
    for (int t = 0; t < n; ++t) {
        if (eligible[t] & (1 << l)) continue;
        const auto& row = tickets[ticket(slots, begin, t)];
        const float2 observed = row.observation[l];
        float error = observed.y - row.predicted[l];
        if (!isfinite(error) || !isfinite(observed.x) || observed.x < 0.f) continue;
        grad = fmaf(error, __half2float(row.x[l][d]), grad);
        bias += error;
        if (!d) energy += observed.x;
        ++count;
    }
    if (!count) return;
    const float rate = .25f / (1.0625f * count);
    tests[l].w[d] += rate * grad;
    if (!d) {
        tests[l].bias += rate * bias / 16.f;
        tests[l].observations += count;
        tests[l].energy += (energy - tests[l].energy * count) / tests[l].observations;
    }
}
}  // namespace

struct Learner {
    int first, layers;
    uint64_t model;
    std::string path;
    Parameters *p = nullptr, *snapshot = nullptr;
    Scratch* scratch = nullptr;
    Ticket* pending = nullptr;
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
        a->p, l, layer, x, a->pending, slots, begin, skip);
    return skip;
}

void replace(Learner* a, int layer, const float* x, float* parts, const float* weights, int n, void* stream) {
    int l = layer - a->first;
    respond(a->p->response + l, &a->scratch->evidence[l], x, parts, weights,
            a->scratch->skip[l], n, static_cast<cudaStream_t>(stream));
}

void settle(Learner* a, const int* slots, const int* begin, int n, void* stream, bool covered) {
    record<<<dim3(n,a->layers),32,0,static_cast<cudaStream_t>(stream)>>>(
        a->scratch, a->pending, a->p->test, slots, begin, a->layers, covered);
}

void commit(Learner* a, const int* slots, const int* begin, const int* verdict, int stride, int n, void* stream) {
    auto s = static_cast<cudaStream_t>(stream);
    grade<<<1,32,0,s>>>(&a->p->stats, a->pending, slots, begin, verdict, stride,
                          n, a->layers, a->scratch->eligible);
    fit<<<dim3(Width/Threads,a->layers),Threads,0,s>>>(a->p->test,a->pending,slots,begin,n,a->scratch->eligible);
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
