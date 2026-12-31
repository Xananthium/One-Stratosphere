// Replay the live fit, a deferred MTP verdict, and a cold restart. Run in
// a temporary directory with STRATA_Q6_LOOKUP pointing at the fitted pack.
// argv[1] is a file of at least 16 FP32 2560-wide reference activations.
#include "strata/kernels/exit_learner.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <string>
#include <unistd.h>

namespace ex = strata::kernels::exit_learner;
constexpr int N = 16, W = 2560, V = 248320, K = 10;
void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
template <typename T>
T* device(const std::vector<T>& v) {
    T* d = nullptr;
    check(cudaMalloc(&d, v.size()*sizeof(T)));
    check(cudaMemcpy(d, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char** argv) try {
    require(argc == 2, "expected an activation file");
    char dir[] = "./test-exit-XXXXXX";
    require(mkdtemp(dir), "test directory");
    std::string path = std::string(dir) + "/aggregate";
    std::vector<float> x(N*W), scores(N*V, -20.f);
    require(bool(std::ifstream(argv[1], std::ios::binary).read(reinterpret_cast<char*>(x.data()), x.size()*4)), "short input");
    std::vector<int> slots(N), begin(N), verdict(4*18), zeros(N);
    for (int t = 0; t < N; ++t) {
        // Same normalized input in every slot. Only the first row is kept.
        for (int i = 0; i < W; ++i) x[t*W+i] = x[i];
        slots[t] = 3-t/4;
        begin[t] = 4*(t/4);
        verdict[18*slots[t]] = 1;
        scores[t*V+V-1] = t%4 ? 0.f : 10.f;
        scores[t*V+17] = 0.f;
    }
    auto *dx = device(x), *logits = device(scores);
    auto *parts = device(std::vector<float>(N*W*K, 2.f)), *weights = device(std::vector<float>(N*K, .2f));
    auto *ids = device(slots), *starts = device(begin), *kept = device(verdict);
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int restart = 0; restart < 2; ++restart) {
        ex::Learner* stage[2] = {ex::create(path.c_str(), 123, 4, 0, 24, s),
                                 ex::create(path.c_str(), 123, 4, 24, 48, s)};
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        const int* masks[2] = {};
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int k = 0; k < 2; ++k) {
            for (int l = 24*k; l < 24*(k+1); ++l) {
                masks[k] = ex::decide(stage[k], l, dx, ids, starts, N, s);
                ex::replace(stage[k], l, dx, parts, weights, N, s);
            }
            ex::settle(stage[k], k ? logits : nullptr, ids, starts, N, s, true);
        }
        check(cudaStreamEndCapture(s, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        for (int j = 0; j < 4; ++j) {
            check(cudaGraphLaunch(exec, s));
            check(cudaStreamSynchronize(s));
            for (int k = 0; k < 2; ++k) {
                std::array<int,N> mask;
                check(cudaMemcpy(mask.data(), masks[k], N*sizeof(int), cudaMemcpyDeviceToHost));
                for (int value : mask)
                    require(value == int(restart || j >= 2), "prefix-only decision or reload");
                ex::relay(stage[k], stage[1], slots.data(), N);
                ex::commit(stage[k], ids, starts, kept, 18, N, s);
            }
            check(cudaStreamSynchronize(s));
            float part = 0;
            check(cudaMemcpy(&part, parts, sizeof(float), cudaMemcpyDeviceToHost));
            if (restart || j >= 2) require(std::abs(part - 2.f*32.f/34.f) < 1.e-4f, "response regression");
            else require(part == 2.f, "ordinary expert was modified");
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        for (auto* a : stage) ex::destroy(a);
    }
    for (auto* p : {dx, logits, parts, weights}) check(cudaFree(p));
    for (auto* p : {ids, starts, kept}) check(cudaFree(p));
    check(cudaStreamDestroy(s));
    for (auto end : {".0-23", ".24-47"}) std::remove((path + end).c_str());
    rmdir(dir);
    std::puts("48 layer replay, prefix feedback and checkpoint restore passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
