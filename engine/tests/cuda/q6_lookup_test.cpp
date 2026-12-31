// Standalone numerical replay. Inputs are a local Q6 pack, its original
// shard, the absolute output.weight offset and a multiple of 2560 FP32
// final activations from public prompts. Optional argmax IDs are int32.
#include "strata/kernels/q6_lookup.hpp"
#include "strata/kernels/q6_head.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace strata::kernels;
namespace lookup = strata::kernels::q6_lookup;

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

int main(int argc, char** argv) try {
    require(argc == 5 || argc == 6, "usage: q6_lookup_test PACK SHARD OFFSET ACTIVATIONS [ARGMAX]");
    constexpr int B = kWindowMaxT, V = lookup::vocab, D = lookup::width;
    std::ifstream file(argv[4], std::ios::binary | std::ios::ate);
    const auto bytes = std::streamoff(file.tellg());
    require(bytes >= B * D * 4 && bytes % (D * 4) == 0, "bad activation file");
    const int n = int(bytes / (D * 4));
    std::vector<float> x(size_t(n) * D);
    require(bool(file.seekg(0).read(reinterpret_cast<char*>(x.data()), bytes)), "activation read failed");
    std::vector<int> ref(n);
    if (argc == 6) {
        std::ifstream ids(argv[5], std::ios::binary);
        require(ids.read(reinterpret_cast<char*>(ref.data()), n * 4) && ids.peek() == EOF, "bad reference IDs");
    }
    std::ifstream f(argv[2], std::ios::binary);
    std::vector<char> raw(lookup::raw_bytes);
    require(bool(f.seekg(std::stoull(argv[3])).read(raw.data(), raw.size())), "cannot read head");
    native_mmvq_set_multi_exact(true);
    Buffer<char> head(raw.size()), q(B * D / 32 * 36);
    check(cudaMemcpy(head.p, raw.data(), raw.size(), cudaMemcpyHostToDevice));
    require(q6_head_stripe(head.p, 0, 14, D, V, Q6HeadLayout::Striped), "needs a striped SM86 target");
    void* pack = lookup::upload(argv[1], raw.data());
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    auto* w = lookup::create(s);
    Buffer<float> in(B * D), tmp(B * D), full(B * V), selected(B * V);
    Buffer<BatchSampleRow> rows(B);
    std::vector<float> a(B * V), z(B * V);
    std::vector<BatchSampleRow> draws(B);
    long long checked = 0, misses = 0, rows_checked = 0;
    for (int b = 1; b <= B; ++b) {
        auto dense = [&] { q6_head(head.p, q.p, tmp.p, full.p, b, s, Q6HeadLayout::Striped); };
        auto screen = [&] { lookup::run(w, pack, head.p, q.p, selected.p, b, rows.p, s); };
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        screen();
        check(cudaStreamEndCapture(s, &graph));
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int off = 0; off < n; off += b) {
            const int start = std::min(off, n - b);
            check(cudaMemcpyAsync(in.p, x.data() + size_t(start) * D, b * D * 4, cudaMemcpyHostToDevice, s));
            for (int j = 0; j < b; ++j)
                native_quantize_q8_1(in.p + j * D, q.p + j * D / 32 * 36, D, 1, s);
            dense();
            check(cudaMemcpyAsync(a.data(), full.p, b * V * 4, cudaMemcpyDeviceToHost, s));
            for (int mixed = 0; mixed <= (off == 0); ++mixed) {
                for (int j = 0; j < b; ++j)
                    draws[j].params.logit_bias = (mixed && j % 2 == 0) ? full.p : nullptr;
                check(cudaMemcpyAsync(rows.p, draws.data(), b * sizeof(draws[0]), cudaMemcpyHostToDevice, s));
                check(cudaGraphLaunch(exec, s));
                check(cudaMemcpyAsync(z.data(), selected.p, b * V * 4, cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                for (int j = 0; j < b; ++j) {
                    int kept = 0, best = 0;
                    const int r = j * V;
                    for (int i = 0; i < V; ++i) {
                        if (a[r + i] > a[r + best]) best = i;
                        if (z[r + i] == -3.e30f) continue;
                        require(std::isfinite(z[r + i]) && !std::memcmp(&a[r + i], &z[r + i], 4),
                                "selected logit differs from striped reference");
                        ++kept;
                    }
                    require(kept == (draws[j].params.logit_bias ? V : lookup::keep), "wrong candidate count");
                    if (argc == 6) require(best == ref[start + j], "wrong reference argmax");
                    misses += z[r + best] != a[r + best];
                    checked += kept;
                    ++rows_checked;
                }
            }
        }
        // The non-indexed path can change its bias with the graph still alive.
        lookup::set_bias(w, true, s);
        lookup::run(w, pack, head.p, q.p, selected.p, b, nullptr, s);
        check(cudaMemcpyAsync(z.data(), selected.p, b * V * 4, cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        require(!std::memcmp(a.data(), z.data(), b * V * 4), "solo bias did not retain every token");
        lookup::set_bias(w, false, s);
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        std::printf("width %d, cumulative rows %lld, logits %lld, excluded winners %lld\n", b, rows_checked, checked, misses);
        std::fflush(stdout);
    }
    lookup::report(w, 0);
    lookup::destroy(w);
    check(cudaFree(pack));
    check(cudaStreamDestroy(s));
    return misses ? 2 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "q6_lookup_test: %s\n", e.what());
    return 1;
}
