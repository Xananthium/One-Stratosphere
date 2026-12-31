// Replay the live fit, a deferred MTP verdict, and a cold restart. Run in
// a temporary directory with STRATA_Q6_LOOKUP pointing at the fitted pack.
// argv[1] is a file of at least 16 FP32 2560-wide reference activations.
#include "strata/core/exit_checkpoint.hpp"
#include "strata/kernels/exit_layout.hpp"
#include "strata/kernels/exit_learner.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace ex = strata::kernels::exit_learner;
constexpr int N = ex::MaxRows, W = ex::Width, K = 10, Windows = 128;
constexpr float Weight = .125f;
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

// The same x predicts a near-constant write on one layer and opposite signs
// on the next. Slightly larger late rows make suffix leakage visible in energy.
float part(bool alternating, int t) {
    const float magnitude = 2.f + (t % 4 >= 2 ? .125f : 0.f);
    return alternating ? (t % 2 ? -2.f : 2.f) * magnitude : magnitude;
}

struct Reference {
    int exact = 0, observations = 0;
    ex::Count skips = 0;
    double sum = 0, energy = 0, prior = 0, quality = 0;

    void observe(bool alternating, int t, bool kept, int skip, float actual) {
        require(skip == 0 || skip == 1, "invalid skip decision");
        if (exact < 2*N) require(!skip, "skip before learning from a nonempty prior");
        if (skip) {
            // Identical inputs give zero slope. The intercept uses every
            // exact row so far, including rows rejected by the verifier.
            const double prediction = sum / (exact + 2.) / (K * Weight);
            require(std::abs(actual - prediction) < 1.e-5, "incorrect routed replacement");
            if (kept) ++skips;
            return;
        }
        require(actual == part(alternating, t), "ordinary expert was modified");
        const double y = actual * K * Weight;
        // Window two has a known prior and a zero forecast. Measure the
        // candidate before updating the response, even for accepted rows.
        if (exact == N) prior = energy / observations;
        if (exact >= N && exact < 2*N && kept) {
            const double error = y - sum / (exact + 2.);
            const double loss = W * error * error;
            quality += (prior - loss) / (prior + loss);
        }
        ++exact;
        sum += y;
        if (kept) {
            ++observations;
            energy += W * y * y;
        }
    }
};

int main(int argc, char** argv) try {
    require(argc == 2, "expected an activation file");
    strata::kernels::q6_lookup::Header header;
    const char* pack = std::getenv("STRATA_Q6_LOOKUP");
    require(pack && std::ifstream(pack, std::ios::binary).read(reinterpret_cast<char*>(&header), sizeof(header)),
            "missing Q6 header");
    char dir[] = "./test-exit-XXXXXX";
    require(mkdtemp(dir), "test directory");
    const std::string full = std::string(dir) + "/full", split = std::string(dir) + "/split";
    std::vector<float> x(N*W);
    require(bool(std::ifstream(argv[1], std::ios::binary).read(reinterpret_cast<char*>(x.data()), x.size()*4)), "short input");
    std::vector<int> slots(N), begin(N), verdict(4*18);
    for (int t = 0; t < N; ++t) {
        if (t) std::copy_n(x.data(), W, x.data() + t*W);
        slots[t] = 3-t/4;
        begin[t] = 4*(t/4);
        verdict[18*slots[t]] = slots[t]+1;  // keep 4, 3, 2, 1 rows
    }
    auto *dx = device(x), *weights = device(std::vector<float>(N*K, Weight));
    auto *ids = device(slots), *starts = device(begin), *kept = device(verdict);
    float *source[2], *parts[2][2];
    constexpr size_t bytes = N*K*W*sizeof(float);
    for (int k = 0; k < 2; ++k) {
        std::vector<float> v(N*K*W);
        for (int t = 0; t < N; ++t) std::fill_n(v.data() + t*K*W, K*W, part(k, t));
        source[k] = device(v);
        for (auto& p : parts[k]) check(cudaMalloc(&p, bytes));
    }
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    auto filename = [](const std::string& path, int k) { return path + (k ? ".24-25" : ".0-1"); };
    auto load = [&](const std::string& path, int k) {
        const auto key = ex::checkpoint_key(123, header, 24*k, 24*k+2);
        auto p = std::make_unique<ex::Parameters>();
        require(strata::core::exit_checkpoint::load(filename(path, k), key, p.get(), sizeof(*p)), "missing checkpoint");
        return p;
    };
    auto replay = [&](const std::string& path, int windows, Reference (&ref)[2][2]) {
        ex::Learner* stage[2] = {ex::create(path.c_str(), 123, 4, 0, 2, s),
                                 ex::create(path.c_str(), 123, 4, 24, 26, s)};
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        const int* masks[2][2];
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int k = 0; k < 2; ++k) {
            for (int l = 0; l < 2; ++l) {
                const int layer = 24*k + l;
                masks[k][l] = ex::decide(stage[k], layer, dx, ids, starts, N, s);
                // Reverse the layer order on the second stage. Each replay
                // must supply fresh exact parts before the in-place repair.
                check(cudaMemcpyAsync(parts[k][l], source[k^l], bytes, cudaMemcpyDeviceToDevice, s));
                ex::replace(stage[k], layer, dx, parts[k][l], weights, N, s);
            }
            ex::settle(stage[k], ids, starts, N, s, true);
        }
        check(cudaStreamEndCapture(s, &graph));
        check(cudaGraphInstantiate(&exec, graph, 0));
        for (int j = 0; j < windows; ++j) {
            check(cudaGraphLaunch(exec, s));
            for (auto* a : stage) ex::commit(a, ids, starts, kept, 18, N, s);
            check(cudaStreamSynchronize(s));
            for (int k = 0; k < 2; ++k) for (int l = 0; l < 2; ++l) {
                int mask[N];
                float actual[N];
                check(cudaMemcpy(mask, masks[k][l], sizeof(mask), cudaMemcpyDeviceToHost));
                check(cudaMemcpy2D(actual, sizeof(float), parts[k][l], K*W*sizeof(float),
                                   sizeof(float), N, cudaMemcpyDeviceToHost));
                for (int t = 0; t < N; ++t)
                    ref[k][l].observe(k^l, t, t-begin[t] < verdict[18*slots[t]], mask[t], actual[t]);
            }
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        for (auto* a : stage) ex::destroy(a);
    };

    Reference uninterrupted[2][2], resumed[2][2];
    replay(full, Windows, uninterrupted);
    replay(split, 2, resumed);
    for (int k = 0; k < 2; ++k) {
        const auto p = load(split, k);
        for (int l = 0; l < 2; ++l) {
            // LMS step 1/4, intercept share 1/17, ten committed examples.
            const double bias = .25 * resumed[k][l].quality / (17 * 10);
            require(std::abs(p->test[l].bias - bias) < 1.e-7, "incorrect pre-update quality target");
        }
    }
    replay(split, Windows/2 - 2, resumed);
    replay(split, Windows/2, resumed);
    for (int k = 0; k < 2; ++k) {
        const auto a = load(full, k), b = load(split, k);
        require(!std::memcmp(a.get(), b.get(), sizeof(*a)), "restart changed learner state");
        const auto& stats = b->stats;
        require(stats.rows == 10*Windows && stats.accepted == 6*Windows && stats.proposed == 12*Windows,
                "MTP prefix accounting");
        for (int l = 0; l < 2; ++l) {
            const auto& r = resumed[k][l];
            const auto& test = b->test[l];
            require(stats.layer[l] == r.skips && test.observations == r.observations,
                    "only exact committed rows may train the predictor");
            require(std::abs(test.energy - r.energy / r.observations) < 1.e-5 * test.energy,
                    "incorrect running mean of squared routed writes");
            const auto& response = b->response[l];
            for (int d = 0; d < W; ++d)
                require(response.count[d] == r.exact && std::abs(response.mean_y[d] - r.sum/r.exact) < 1.e-9,
                        "response did not learn every exact row");
        }
        std::printf("stage %d kept=%llu predictable=%llu alternating=%llu\n",
                    k, stats.rows, stats.layer[k], stats.layer[1-k]);
        require(stats.layer[k] > stats.layer[1-k] + stats.rows/2, "layers failed to learn distinct skip rates");
        std::remove(filename(full, k).c_str());
        std::remove(filename(split, k).c_str());
    }
    for (auto& layer : parts) for (auto* p : layer) check(cudaFree(p));
    for (auto* p : {dx, weights, source[0], source[1]}) check(cudaFree(p));
    for (auto* p : {ids, starts, kept}) check(cudaFree(p));
    check(cudaStreamDestroy(s));
    rmdir(dir);
    std::puts("layer-local replay, prefix feedback and exact checkpoint restore passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
