// Replay the actual CUDA sampler, singleton IF and batched WHILE nodes
// without model weights. The host reference sorts all prefix survivals.
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/mtp_batch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if STRATA_CUDA_DRAFT_EXIT
namespace {
using namespace strata::kernels;
using namespace strata::core;
constexpr int width = MtpInputs::capacity, depth = 7, nv = 8192 + 9, heads = 13;

void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "adaptive MTP: %s\n", what); std::exit(1); }
}
void check(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }

struct Buffers {
    MtpRow rows[width];
    SamplerParams params[width];
    float logits[width * nv], residual[width * heads], probs[width], features[width][depth], gate[width][depth];
    int ids[width], tokens[width], positions[width * heads], out[width][depth], threshold_bits;
    alignas(16) int steps[width * kStepCount];
    int ring[width][kCoupledHistCap + depth], q[width][depth * kSpecQStride];
    alignas(8) int scratch[width][3 * 2 * (kSpecQEntries + 1)];
};

Buffers inputs(Buffers* d) {
    Buffers h{};
    std::fill_n(h.logits, width * nv, -INFINITY);
    for (int t = 0; t < width; ++t) {
        auto& r = h.rows[t];
        r.params = d->params + t;
        r.history = d->ring[t];
        r.q = d->q[t];
        r.candidates = d->scratch[t];
        r.tokens = d->out[t];
        r.probabilities = d->gate[t];
        r.features = d->features[t];
        r.depth = depth;
        r.draft.plan.budget = depth;
        r.draft.plan.fit.slope = 0;
        for (float& b : r.draft.plan.fit.bias) b = 0;
        for (float& s : r.draft.survival) s = 1;  // stale high-confidence tail
        h.params[t].top_k = 2;
        h.params[t].top_p = 1;
        h.logits[t * nv] = std::log(3.f);
        h.logits[t * nv + 1] = 0;
        std::fill_n(h.out[t], depth, -1);
        std::fill_n(h.features[t], depth, NAN);
        std::fill_n(h.q[t], depth * kSpecQStride, -1);
    }
    return h;
}

double full_feature(const float* logits, double temperature) {
    const auto best = std::max_element(logits, logits + nv);
    double tail = 0;
    for (const float* x = logits; x != logits + nv; ++x)
        if (x != best) tail += std::exp((double(*x) - *best) / temperature);
    return std::clamp(-std::log(tail), -40., 40.);
}

cudaGraphExec_t finish(cudaStream_t stream, cudaGraph_t parent) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamEndCapture(stream, &graph));
    if (parent) graph = parent;
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(cudaGraphDestroy(graph));
    return exec;
}

void singleton(Buffers* d, cudaStream_t stream) {
    cudaGraphExec_t exec[depth];
    for (int j = 0; j < depth; ++j) {
        cudaGraph_t parent = nullptr;
        if (j) check(begin_draft_step(stream, &d->gate[0][j-1], &d->threshold_bits, parent, &d->rows[0].draft, j));
        else check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        spec_draft_sample(d->logits, nv, nullptr, nullptr, nv, d->params, d->ring[0], kCoupledHistCap, j,
                          d->steps, d->scratch[0], &d->out[0][j], &d->gate[0][j], d->q[0], 1, 1, stream,
                          &d->rows[0].draft, d->features[0]);
        exec[j] = finish(stream, parent);
    }
    auto run = [&](Buffers& h, int count) {
        check(cudaMemcpyAsync(d, &h, sizeof h, cudaMemcpyHostToDevice, stream));
        for (auto e : exec) check(cudaGraphLaunch(e, stream));
        check(cudaMemcpyAsync(&h, d, sizeof h, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int j = 0; j < depth; ++j) {
            require((h.out[0][j] >= 0) == (j < count), "IF draft count");
            require((h.q[0][j * kSpecQStride] >= 0) == (j < count), "IF stale q");
            if (j >= count) require(std::isnan(h.features[0][j]), "IF stale feature");
        }
    };
    const struct { int budget; float stop; int count; float price = 0; } cases[] = {
        {1, 0, depth}, {0, 0, 1}, {2, .01f, 2}, {7, .125f, 3}, {7, .126f, 2}, {7, .3f, 1},
        {7, .125f, 2, .125f}, {7, .126f, 1, .125f},
    };
    for (auto c : cases) {
        auto h = inputs(d);
        h.rows[0].draft.plan.budget = c.budget;
        h.rows[0].draft.plan.threshold = c.stop;
        h.rows[0].draft.plan.row_price = c.price;
        run(h, c.count);
    }
    bool drew_second = false;
    for (int seed = 0; seed < 32; ++seed) {
        auto h = inputs(d);
        h.params[0].seed = seed;
        auto plain = h;
        plain.rows[0].draft.plan.budget = -1;
        run(plain, depth);
        run(h, depth);
        require(!std::memcmp(h.out[0], plain.out[0], sizeof h.out[0]) &&
                !std::memcmp(h.q[0], plain.q[0], sizeof h.q[0]), "changed Philox draws or sparse q");
        const int pick = h.out[0][0];
        require(std::abs(h.gate[0][0] - (pick ? .25f : .75f)) < 1e-6f, "drawn probability gate");
        require(std::abs(h.features[0][0] - std::log(3.f)) < 1e-6f, "draw-dependent score");
        if (pick == 1 && !drew_second) {
            drew_second = true;
            auto gated = inputs(d);
            gated.params[0].seed = seed;
            const float threshold = .5f;
            std::memcpy(&gated.threshold_bits, &threshold, sizeof(float));
            auto legacy = gated;
            legacy.rows[0].draft.plan.budget = -1;
            run(legacy, 1);
            run(gated, depth);  // adaptive stopping replaces the pick gate
        }
    }
    require(drew_second, "missing non-argmax draw");
    const struct { int k; float peak, temp, top_p, min_p, feature; } scores[] = {
        {2, 25, 1, 1, 0, 25}, {2, 60, 1, 1, 0, 40}, {2, 2, .5f, 1, 0, 4},
        {2, 2, 1, .75f, 0, 2}, {2, 2, 1, 1, .5f, 2}, {1, 2, 1, 1, 0, 2},
        {64, 0, 1, 1, 0, -std::log(63.f)},
    };
    for (auto s : scores) {
        auto h = inputs(d);
        h.params[0].top_k = s.k;
        h.params[0].temperature = s.temp;
        h.params[0].top_p = s.top_p;
        h.params[0].min_p = s.min_p;
        h.logits[0] = s.peak;
        if (s.k == 64) std::fill_n(h.logits, 64, 0.f);
        run(h, depth);
        require(std::abs(h.features[0][0] - s.feature) < 1e-5f, "top log-odds before filters");
    }
    for (int rep = 0; rep < 4; ++rep) {
        auto h = inputs(d);
        // A one-hot truncated q, dense tails, ties across warps and blocks,
        // an empty middle block, a partial final block and a penalty.
        h.params[0].top_k = 1;
        h.params[0].temperature = .73f;
        h.rows[0].draft.plan.budget = 0;
        if (rep != 1)
            for (int i = 0; i < nv; ++i) h.logits[i] = .001f * (i % 1801);
        h.logits[0] = h.logits[2048] = h.logits[nv - 1] = 5;
        if (rep == 2) h.logits[nv - 1] = 28;
        if (rep == 3) {
            h.params[0].penalty_last_n = 1;
            h.params[0].penalty_present = 3.f;
            h.ring[0][kCoupledHistCap - 1] = 0;
        }
        run(h, 1);
        const double feature = full_feature(h.logits, h.params[0].temperature);
        require(h.gate[0][0] == 1 && std::abs(h.features[0][0] - feature) < 1e-5, "full head vs CPU");
    }
    for (float value : {-INFINITY, INFINITY, NAN}) {
        auto h = inputs(d);
        if (value == -INFINITY) std::fill_n(h.logits, nv, -INFINITY);
        h.logits[nv - 1] = value;
        h.rows[0].draft.plan.threshold = .01f;
        run(h, 1);
        require(std::isnan(h.features[0][0]) && h.rows[0].draft.confidence == 0, "invalid row");
    }
    for (auto e : exec) check(cudaGraphExecDestroy(e));
}

// Sampled rows have q=(.75, .25), greedy rows use confidence .5. min_p is
// either disabled or 1, so the reference needs no Philox implementation.
void reference(const Buffers& h, int n, int* counts, double* features) {
    std::vector<double> all;
    double survival[width] = {1, 1, 1, 1};
    int budget = 0;
    for (int t = 0; t < n; ++t) {
        const auto& r = h.rows[t];
        features[t] = full_feature(h.logits + t * nv, h.params[t].temperature);
        if (r.draft.plan.budget < 0) counts[t] = r.min_p > 0 ? 1 : r.depth;
        else budget += r.draft.plan.budget;
    }
    for (int j = 0; j < depth; ++j) {
        double predicted[width]{}, threshold = 0;
        for (int t = 0; t < n; ++t) {
            const auto& r = h.rows[t];
            const auto& plan = r.draft.plan;
            if (plan.budget < 0 || j >= r.depth) continue;
            const double p = 1 / (1 + std::exp(-(plan.fit.slope * features[t] + plan.fit.bias[j])));
            all.push_back(survival[t] *= p);
            ++counts[t];
            if (j + 1 < r.depth) {
                threshold += plan.threshold;
                predicted[t] = survival[t] * p;
            }
        }
        if (!budget) break;
        std::sort(all.rbegin(), all.rend());
        const double edge = budget <= int(all.size()) ? all[budget - 1] : 0;
        double gain = 0;
        for (int t = 0; t < n; ++t)
            gain += std::max(0., predicted[t] - std::max(edge, double(h.rows[t].draft.plan.row_price)));
        if (gain < threshold) break;
    }
}

void batch(Buffers* d, cudaStream_t stream, int n) {
    cudaGraph_t parent;
    cudaGraphConditionalHandle handle;
    check(mtp_begin_loop(stream, parent, handle));
    mtp_sample(d->rows, n, d->logits, nv, nullptr, nullptr, nv, d->steps, d->ids, d->probs, 1, 1, stream);
    mtp_advance(handle, d->rows, n, d->tokens, d->steps, d->positions, heads, d->ids, d->probs, stream);
    auto exec = finish(stream, parent);
    for (int rep = 0; rep < 48; ++rep) {
        auto h = inputs(d);
        MtpInputs in{};
        for (int t = 0; t < n; ++t) {
            auto& r = h.rows[t];
            auto& plan = r.draft.plan;
            plan.budget = (rep / 3 + t) % 4;
            plan.threshold = .033f * (rep % 7);
            plan.row_price = .071f * ((rep + t) % 4);
            h.logits[t * nv + 4096] = -.7f * t;
            h.logits[t * nv + nv - 1] = -1.5f;
            plan.fit.slope = .42f;
            for (int j = 0; j < depth; ++j) plan.fit.bias[j] = (t % 2 ? -1.2f : 1.1f) - .09f * j;
            // Identical confidence and survival values across lanes put
            // ties on both sides of the verifier budget.
            if (rep >= 36) {
                plan.fit.slope = 0;
                for (int j = 0; j < depth; ++j) plan.fit.bias[j] = 1.f;
            }
            r.window = t == 0 ? 0 : t == 1 ? 1 : 22;
            if (rep % 6 == t) plan.budget = -1;
            if (rep % 12 == t) {
                r.params = nullptr;
                h.ids[t] = 7;
                h.probs[t] = .5f;
            }
            if (rep % 9 == t) r.min_p = 1;
            if (rep % 5 == t) r.depth = t + 1;
            in.lane[t] = {r, d->logits + t * nv, 1, 20 + t, 8};
        }
        int counts[width]{};
        double features[width]{};
        reference(h, n, counts, features);
        check(cudaMemcpyAsync(d, &h, sizeof h, cudaMemcpyHostToDevice, stream));
        check(mtp_gather(in, n, d->rows, d->residual, heads, d->tokens, d->steps, d->positions, heads, stream));
        int32_t initial[width * kStepCount]{};
        check(cudaMemcpyAsync(initial, d->steps, sizeof initial, cudaMemcpyDeviceToHost, stream));
        check(cudaGraphLaunch(exec, stream));
        check(cudaMemcpyAsync(&h, d, sizeof h, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int t = 0; t < n; ++t) {
            const int window = in.lane[t].row.window, cells = in.lane[t].cell + 1;
            require(initial[t * kStepCount + kStepNKv] == cells &&
                    initial[t * kStepCount + kStepWidth] == (window ? std::min(cells, window) : cells),
                    "gather publishes draft suffix");
            for (int j = 0; j < depth; ++j) {
                require((h.out[t][j] >= 0) == (j < counts[t]), "WHILE count vs sorted edge");
                const bool sampled = j < counts[t] && h.rows[t].params;
                require((h.q[t][j * kSpecQStride] >= 0) == sampled, "WHILE stale q");
                const bool scored = j < counts[t] && h.rows[t].draft.plan.budget >= 0;
                require(scored ? std::abs(h.features[t][j] - features[t]) < 1e-5
                               : std::isnan(h.features[t][j]), "WHILE score");
            }
            require(!h.tokens[t] && !h.steps[t * kStepCount + kStepWidth], "inactive row metadata");
            for (int i = 0; i < heads; ++i) require(!h.positions[t * heads + i], "inactive position");
        }
    }
    check(cudaGraphExecDestroy(exec));
}
}  // namespace
#endif

int main() {
#if STRATA_CUDA_DRAFT_EXIT
    cudaStream_t stream;
    Buffers* d;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMalloc((void**)&d, sizeof(Buffers)));
    require(strata::kernels::coupled_draft_scratch_bytes(nv) <= sizeof d->scratch[0], "test scratch capacity");
    singleton(d, stream);
    for (int n = 2; n <= width; ++n) batch(d, stream, n);
    check(cudaFree(d));
    check(cudaStreamDestroy(stream));
    std::puts("MTP adaptive draft: sparse q, IF replay and batched WHILE match host references");
#else
    std::puts("MTP adaptive draft: CUDA conditional graphs unavailable");
#endif
}
