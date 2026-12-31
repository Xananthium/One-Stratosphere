#pragma once
// Include once, at file scope in verify_kernels.cu.
#include "strata/kernels/gdn_budget.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>

namespace strata::kernels::gdn_budget {

// One caller per (request, head, proposed row). The ticket only schedules the
// audit. Rejected branches never train the controller. Atomic tickets avoid
// repeatedly auditing the same heads when requests share one launch.
__device__ __forceinline__ Plan plan(View v, int h) {
    Counter& c = v.heads[h];
    return choose(v, h, atomicAdd(&c.visits, 1ull), atomicAdd(&c.guard, 0ull));
}

// One caller per committed row. Only an actual full comparison is a label.
// Simultaneously committing requests apply independent updates to a shared
// head. The guard and its recovery progress are one atomic value.
__device__ __forceinline__ void observe(View v, int h, int live, int skipped, bool audit,
                                        float rms, bool overflow, bool avoided) {
    Counter& c = v.heads[h];
    atomicAdd(&c.committed, 1ull);
    if (live > 0) atomicAdd(&c.live, static_cast<Count>(live));
    if (avoided) atomicAdd(&c.avoided, 1ull);
    if (!audit && skipped > 0) atomicAdd(&c.skipped, static_cast<Count>(skipped));
    if (overflow) atomicAdd(&c.overflows, 1ull);
    if (!audit) return;
    atomicAdd(&c.audits, 1ull);
    if (!(rms >= 0.f && rms <= v.tolerance)) atomicAdd(&c.misses, 1ull);
    Count guard = atomicAdd(&c.guard, 0ull);
    for (;;) {
        const Count next = next_guard(guard, v.tolerance, rms, skipped);
        if (next == guard) break;
        const Count seen = atomicCAS(&c.guard, guard, next);
        if (seen == guard) break;
        guard = seen;
    }
}

// A periodic copy can overlap commits on several verifier streams. Reading
// live counters by DMA would race their updates. Collect atomic values into
// a mapped staging buffer instead. Periodic statistics can straddle a commit,
// but no policy word can tear. The final copy is quiescent.
__global__ void collect(Counter* src, Counter* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Counter& c = src[i];
    dst[i] = {atomicAdd(&c.visits, 0ull), atomicAdd(&c.committed, 0ull),
              atomicAdd(&c.live, 0ull), atomicAdd(&c.skipped, 0ull),
              atomicAdd(&c.overflows, 0ull), atomicAdd(&c.audits, 0ull),
              atomicAdd(&c.misses, 0ull), atomicAdd(&c.guard, 0ull), atomicAdd(&c.avoided, 0ull),
              atomicAdd(&c.cold, 0ull), atomicAdd(&c.dense, 0ull)};
}

struct Policy {
    int device, first, layers;
    int users = 1;
    View view;
    history::Profile file;
    Counter *host = nullptr, *mapped = nullptr;
    cudaStream_t stream = nullptr;
    std::thread worker;
    std::mutex lock;
    std::condition_variable wake;
    bool stopping = false;
    bool initialized = false;
    Count saved = 0;

    Policy(int d, int start, int n, View v)
        : device(d), first(start), layers(n), view(v),
          file(std::getenv("STRATA_GDN_PROFILE"), d, start, n, v) {}

    void report(const char* what) const {
        Counter sum{};
        for (std::size_t i = 0; i < file.count; ++i) {
            const Counter& c = host[i];
            sum.visits += c.visits;
            sum.committed += c.committed;
            sum.live += c.live;
            sum.skipped += c.skipped;
            sum.overflows += c.overflows;
            sum.audits += c.audits;
            sum.misses += c.misses;
            sum.avoided += c.avoided;
            sum.dense += c.dense;
            sum.guard += c.guard != 0;
        }
        std::fprintf(stderr, "strata: GDN expiry GPU %d gdn=[%d,%d) %s visits=%llu committed=%llu "
                     "live=%llu skipped=%llu overflows=%llu audits=%llu misses=%llu matrices_avoided=%llu dense=%llu tightened_heads=%llu\n",
                     device, first, first + layers, what, sum.visits, sum.committed, sum.live, sum.skipped,
                     sum.overflows, sum.audits, sum.misses, sum.avoided, sum.dense, sum.guard);
    }

    void save() {
        if (file.path.empty()) return;
        const Count current = file.checksum(host);
        if (current == saved) return;
        if (file.write(host)) saved = current;
        else std::fprintf(stderr, "strata: could not save GDN profile for GPU %d\n", device);
    }

    void run() {
        if (cudaSetDevice(device) == cudaSuccess) {
            for (;;) {
                {
                    std::unique_lock<std::mutex> guard(lock);
                    if (wake.wait_for(guard, std::chrono::seconds(30), [this] { return stopping; })) return;
                }
                const int n = static_cast<int>(file.count);
                collect<<<(n + 127) / 128, 128, 0, stream>>>(view.heads, mapped, n);
                if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) break;
                save();
            }
        }
        std::fprintf(stderr, "strata: GDN periodic snapshot failed on GPU %d\n", device);
    }

    ~Policy() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> guard(lock);
                stopping = true;
            }
            wake.notify_one();
            worker.join();
        }
        int previous = -1;
        cudaGetDevice(&previous);
        if (previous != device) cudaSetDevice(device);
        if (initialized) {
            const std::size_t bytes = file.count * sizeof(Counter);
            if (cudaMemcpyAsync(host, view.heads, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                cudaStreamSynchronize(stream) == cudaSuccess) {
                report("total");
                save();
            } else std::fprintf(stderr, "strata: GDN final snapshot failed on GPU %d\n", device);
        }
        if (stream) cudaStreamDestroy(stream);
        if (view.heads) cudaFree(view.heads);
        if (host) cudaFreeHost(host);
        if (previous >= 0 && previous != device) cudaSetDevice(previous);
    }
};

namespace {
// Even/odd windows and independent verifier lanes on one stage share one
// writer. No registry access or host synchronization at kernel launch.
std::mutex owners_lock;
std::vector<Policy*> owners;
}

bool init(Policy*& policy, int first_gdn, int n_gdn, std::string& err) {
    if (!enabled() || n_gdn == 0) return true;
    constexpr auto& g = core::kCompiledGeometry;
    if (policy || first_gdn < 0 || n_gdn < 0 || first_gdn > g.n_gdn_layers() - n_gdn) {
        err = "invalid GDN expiry policy lifecycle or layer range";
        return false;
    }
    int device;
    if (cudaGetDevice(&device) != cudaSuccess) {
        err = "GDN expiry could not identify the current GPU";
        return false;
    }
    std::lock_guard<std::mutex> guard(owners_lock);
    for (Policy* p : owners) {
        if (p->device == device && p->first == first_gdn && p->layers == n_gdn) {
            ++p->users;
            policy = p;
            return true;
        }
    }
    View v;
    if (!settings(v, err)) return false;
    v.width = static_cast<int>(g.ssm_v_heads);
    v.first_head = static_cast<unsigned>(first_gdn * v.width);
    auto p = std::make_unique<Policy>(device, first_gdn, n_gdn, v);
    const std::size_t bytes = p->file.count * sizeof(Counter);
    if (cudaMalloc(reinterpret_cast<void**>(&p->view.heads), bytes) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&p->host), bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void**>(&p->mapped), p->host, 0) != cudaSuccess ||
        cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking) != cudaSuccess) {
        err = "GDN expiry could not allocate policy buffers";
        return false;
    }
    std::memset(p->host, 0, bytes);
    const auto status = p->file.read(p->host);
    if (status == history::Read::Invalid) {
        std::fprintf(stderr, "strata: invalid GDN profile on GPU %d, leaving file intact and learning in memory\n", device);
        p->file.path.clear();
    }
    if (status == history::Read::Loaded) p->report("restored");
    p->saved = p->file.checksum(p->host);
    if (cudaMemcpyAsync(p->view.heads, p->host, bytes, cudaMemcpyHostToDevice, p->stream) != cudaSuccess ||
        cudaStreamSynchronize(p->stream) != cudaSuccess) {
        err = "GDN expiry policy upload failed";
        return false;
    }
    p->initialized = true;
    if (!p->file.path.empty()) p->worker = std::thread(&Policy::run, p.get());
    owners.push_back(p.get());
    policy = p.release();
    return true;
}

View layer(Policy* p, int global_gdn) {
    if (!p || global_gdn < p->first || global_gdn >= p->first + p->layers) return {};
    return p->view.offset(global_gdn - p->first);
}

void destroy(Policy*& policy) {
    if (!policy) return;
    std::lock_guard<std::mutex> guard(owners_lock);
    Policy* p = policy;
    policy = nullptr;
    if (--p->users) return;
    owners.erase(std::find(owners.begin(), owners.end(), p));
    delete p;
}

}  // namespace strata::kernels::gdn_budget
