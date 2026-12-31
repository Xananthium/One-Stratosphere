// SM86 Flash-Next Q8_0 HC read with synthetic weights. Check both up
// projections against independent CPU dots and time fixed-input replays.
#include "strata/core/gate6.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;

namespace {
constexpr int N = 2560, HC = 4, D = HC * N, LR = 320, W = kFusedGrWideT;
constexpr int Rank = kGate6Rank, Keep = kGate6Keep, QBytes = N / 32 * 36;

void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "gate6: %s\n", cudaGetErrorString(status));
    std::exit(1);
}

template<class T> struct Device {
    T* p;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    ~Device() { cudaFree(p); }
    std::vector<T> read(int n) const {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
};

struct Q8 { uint16_t scale; int8_t code[32]; };
static_assert(sizeof(Q8) == 34);
struct Input { float r[D], bo[N], prev[HC]; };
struct Output { float r[D], rs[HC], inj[HC], mixed[N]; };
struct Sample { unsigned long long end; float lo[LR], xn[D]; };
static_assert(sizeof(Sample) == (2 + LR + D) * sizeof(float));

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

double dot(const Q8* row, const double* x, int n) {
    double sum = 0;
    for (int i = 0; i < n; i += 32) {
        const double scale = f32_from_f16(row->scale);
        for (int j = 0; j < 32; ++j) sum += scale * row->code[j] * x[i + j];
        ++row;
    }
    return sum;
}

float time_us(FusedGrArgs* args, int n, float* scratch, cudaStream_t s) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    fused_gr_read_multi(args, n, scratch, s);
    check(cudaStreamEndCapture(s, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    cudaEvent_t a, b;
    check(cudaEventCreate(&a));
    check(cudaEventCreate(&b));
    constexpr int runs = 200;
    for (int i = 0; i < 20; ++i) check(cudaGraphLaunch(exec, s));
    check(cudaEventRecord(a, s));
    for (int i = 0; i < runs; ++i) check(cudaGraphLaunch(exec, s));
    check(cudaEventRecord(b, s));
    check(cudaEventSynchronize(b));
    float ms;
    check(cudaEventElapsedTime(&ms, a, b));
    check(cudaEventDestroy(a));
    check(cudaEventDestroy(b));
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    return ms * 1000 / runs;
}
}  // namespace

int main() {
    if (!fused_gr_gate6_supported()) {
        std::fprintf(stderr, "gate6 requires SM86 Flash-Next\n");
        return 77;
    }
    // Use nonzero low bytes and multiple blocks, including a partial CTA.
    // The learned tables are bound to every byte of the quantized matrix.
    {
        constexpr int blocks = 19;
        std::vector<uint16_t> input(32 * blocks, 0);
        for (int b = 0; b < blocks; ++b) input[32 * b + b] = bf16_from_f32(float(b + 1));
        Device<uint16_t> src(input);
        Device<Q8> packed(blocks);
        check(cudaMemset(packed.p, 0, blocks * sizeof(Q8)));
        fused_gr_quantize_q8_0(src.p, reinterpret_cast<uint8_t*>(packed.p), blocks, nullptr);
        auto result = packed.read(blocks);
        for (int b = 0; b < blocks; ++b) {
            if (result[b].scale != f16_from_f32(float(b + 1) / 127.f) || result[b].code[b] != 127) {
                std::fprintf(stderr, "gate6: Q8 scale/code mismatch in block %d\n", b);
                return 1;
            }
        }
    }
    std::mt19937 rng(4321);
    auto sample = [&] { return std::uniform_real_distribution<float>(-1, 1)(rng); };
    std::vector<Q8> down(LR * D / 32), up(D * LR / 32);
    for (auto* matrix : {&down, &up}) {
        for (auto& block : *matrix) {
            block.scale = f16_from_f32((1 + (rng() % 4)) / 4096.f);
            for (auto& q : block.code) q = int(rng() % 255) - 127;
        }
    }
    std::vector<float> norm(D), pack(Rank * LR + (Rank + 2) * D + Keep);
    std::vector<uint16_t> inject(HC * D);
    for (auto& v : norm) v = 1 + sample() * .25f;
    for (auto& v : inject) v = bf16_from_f32(sample() * .02f);
    float* A = pack.data(), *bias = A + Rank * LR, *B = bias + D;
    float* keep = B + Rank * D, *slot = keep + Keep;
    for (int i = 0; i < Rank * LR; ++i) A[i] = sample() * .1f;
    for (int i = 0; i < D; ++i) bias[i] = sample() * .5f;
    for (int i = 0; i < Rank * D; ++i) B[i] = sample() * .6f;
    // Both endpoints and noncontiguous rows across all four streams.
    for (int i = 0; i < Keep; ++i) {
        const int row = i * (D - 1) / (Keep - 1);
        keep[i] = float(row);
        slot[row] = float(i + 1);
    }

    std::vector<Input> in(W);
    std::vector<Output> ref(W);
    std::vector<Sample> samples(W);
    std::vector<float> approx(W * N);
    for (int t = 0; t < W; ++t) {
        auto& x = in[t];
        auto& y = ref[t];
        for (auto& v : x.r) v = sample();
        for (auto& v : x.bo) v = sample() * .3f;
        for (auto& v : x.prev) v = sample() * 4;
        double xn[D], lo[LR], z[Rank] = {};
        for (int c = 0; c < HC; ++c) {
            double ss = 0;
            for (int d = 0; d < N; ++d) {
                const int i = c * N + d;
                xn[i] = x.r[i] + x.bo[d] * 2 * sigmoid(x.prev[c] / HC);
                y.r[i] = float(xn[i]);
                ss += xn[i] * xn[i];
            }
            const double rs = 1 / std::sqrt(ss / N + 1e-6);
            y.rs[c] = float(rs);
            for (int i = c * N; i < (c + 1) * N; ++i) xn[i] *= norm[i] * rs;
        }
        std::copy_n(xn, D, samples[t].xn);
        for (int c = 0; c < HC; ++c) {
            double sum = 0;
            for (int i = 0; i < D; ++i) sum += f32_from_bf16(inject[c * D + i]) * xn[i];
            y.inj[c] = float(sum);
        }
        for (int j = 0; j < LR; ++j) {
            const double v = dot(&down[j * (D / 32)], xn, D) / HC;
            lo[j] = v * sigmoid(v);
            samples[t].lo[j] = float(lo[j]);
            for (int k = 0; k < Rank; ++k) z[k] += A[k * LR + j] * lo[j];
        }
        for (int d = 0; d < N; ++d) {
            double full = 0, reduced = 0;
            for (int c = 0; c < HC; ++c) {
                const int i = c * N + d;
                const double exact = dot(&up[i * (LR / 32)], lo, LR);
                double pred = bias[i];
                for (int k = 0; k < Rank; ++k) pred += B[k * D + i] * z[k];
                full += xn[i] * sigmoid(exact);
                reduced += xn[i] * sigmoid(slot[i] ? exact : pred);
            }
            y.mixed[d] = float(full / HC);
            approx[t * N + d] = float(reduced / HC);
        }
    }

    Device<Q8> qd(down), qu(up);
    Device<uint16_t> wi(inject);
    Device<Input> input(in);
    Device<Output> out(W);
    Sample* captured;
    float* mapped;
    using strata::core::Gate6Set;
    constexpr int gates = Gate6Set::survey_count;
    check(cudaHostAlloc(reinterpret_cast<void**>(&captured), gates * sizeof(Sample), cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), captured, 0));
    Device<float> wn(norm), model(pack), scratch(W * D), lo(W * LR);
    Device<uint8_t> qmix(W * QBytes), qref(W * QBytes);
    Device<unsigned> counters(N / 32);
    Device<unsigned long long> count(gates);
    cudaStream_t s;
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    FusedGrArgs args[W];
    for (int t = 0; t < W; ++t) {
        auto& a = args[t];
        a.apply = true;
        a.bo_prev = input.p[t].bo;
        a.inj_prev = input.p[t].prev;
        a.q8_down = reinterpret_cast<uint8_t*>(qd.p);
        a.q8_up = reinterpret_cast<uint8_t*>(qu.p);
        a.w_norm = wn.p;
        a.w_inject = wi.p;
        a.lo = lo.p + t * LR;
        a.rs = out.p[t].rs;
        a.inject_out = out.p[t].inj;
        a.R_out = out.p[t].r;
        a.mixed = out.p[t].mixed;
        a.q8_mixed = qmix.p + t * QBytes;
        a.q8_cnt = counters.p;
    }
    float worst[2] = {};
    for (int n = 1; n <= W; ++n) {
        float us[2] = {};
        for (int arm : {0, 1}) {
            for (int t = 0; t < W; ++t) {
                auto& a = args[t];
                a.gate6 = arm ? model.p : nullptr;
                a.gate6_count = t == 0 ? count.p : nullptr;
            }
            check(cudaMemsetAsync(count.p, 0, sizeof(*count.p), s));
            auto read_in_place = [&] {
                check(cudaMemsetAsync(counters.p, 0, N / 32 * sizeof(unsigned), s));
                check(cudaMemsetAsync(qmix.p, 0x5a, n * QBytes, s));
                check(cudaMemsetAsync(out.p, 0xff, n * sizeof(Output), s));
                for (int t = 0; t < n; ++t) {
                    args[t].R = args[t].R_out;
                    check(cudaMemcpyAsync(args[t].R_out, input.p[t].r, D * sizeof(float), cudaMemcpyDeviceToDevice, s));
                }
                return fused_gr_read_multi(args, n, scratch.p, s);
            };
            const bool wrote = read_in_place();
            for (int t = 0; t < n; ++t)
                native_quantize_q8_1(args[t].mixed, qref.p + t * QBytes, N, 1, s);
            check(cudaStreamSynchronize(s));
            const auto rows = count.read(1)[0];
            if (rows != static_cast<unsigned>(arm * n)) {
                std::fprintf(stderr, "gate6=%d T=%d counted %llu rows\n", arm, n, rows);
                return 2;
            }
            const auto quantized = qref.read(n * QBytes);
            if (!wrote || qmix.read(n * QBytes) != quantized) {
                std::fprintf(stderr, "gate6=%d T=%d Q8_1 %s\n", arm, n, wrote ? "bytes differ" : "missing");
                return 2;
            }
            const auto result = out.read(n);
            auto compare = [&](int t, const char* field, const float* got, const float* want, int len) {
                for (int i = 0; i < len; ++i) {
                    const float err = std::abs(got[i] - want[i]);
                    if (!(err <= 1e-5f)) {
                        std::fprintf(stderr, "gate6=%d T=%d token=%d %s[%d] %.9g expected %.9g\n",
                                     arm, n, t, field, i, got[i], want[i]);
                        std::exit(2);
                    }
                    worst[arm] = std::max(worst[arm], err);
                }
            };
            for (int t = 0; t < n; ++t) {
                compare(t, "residual", result[t].r, ref[t].r, D);
                compare(t, "rs", result[t].rs, ref[t].rs, HC);
                compare(t, "inject", result[t].inj, ref[t].inj, HC);
                compare(t, "mixed", result[t].mixed, arm ? &approx[t * N] : ref[t].mixed, N);
            }
            // Sampling must preserve the in-place read, including the BF16 injection.
            // Change the first input on the warm-up so an unwanted write is visible
            // even if it leaves the end marker untouched.
            args[0].gate6_sample = mapped;
            constexpr int slice = kFusedGrMaxT;
            for (int warm : {0, slice}) {
                check(cudaMemsetAsync(count.p, 0, sizeof(*count.p), s));
                std::memset(captured, 0xff, sizeof(Sample));
                if (warm) {
                    for (int t = 0; t < warm; ++t) args[t].R = input.p[(t + 1) % W].r;
                    fused_gr_read_multi(args, warm, scratch.p, s);
                    check(cudaStreamSynchronize(s));
                }
                const auto previous = *captured;
                const bool published = read_in_place();
                check(cudaStreamSynchronize(s));
                const auto& observed = *captured;
                const auto sampled = out.read(n);
                if (!published || qmix.read(n * QBytes) != quantized ||
                    count.read(1)[0] != static_cast<unsigned>(warm + n) ||
                    std::memcmp(result.data(), sampled.data(), n * sizeof(Output))) {
                    std::fprintf(stderr, "gate6=%d T=%d warm=%d sampling changed output or row count\n", arm, n, warm);
                    return 2;
                }
                // A stride of 17 reaches token 9 in the second slice after
                // eight warm-up rows. It must gather both vectors there.
                const int row = warm ? 17 - warm : 0;
                if (n <= row) {
                    if (std::memcmp(&previous, &observed, sizeof(Sample))) {
                        std::fprintf(stderr, "gate6=%d T=%d overwrote skipped sample\n", arm, n);
                        return 2;
                    }
                    continue;
                }
                const unsigned end = warm + row + 1;
                if (observed.end != end) {
                    std::fprintf(stderr, "gate6=%d T=%d sample end %llu expected %u\n", arm, n, observed.end, end);
                    return 2;
                }
                compare(row, "sample.lo", observed.lo, samples[row].lo, LR);
                compare(row, "sample.xn", observed.xn, samples[row].xn, D);
            }
            args[0].gate6_sample = nullptr;
            if (n == 1 || n == 4 || n == 6 || n == 8) {
                // Separate R and R_out for repeated reads of the same input.
                for (int t = 0; t < n; ++t) args[t].R = input.p[t].r;
                args[0].gate6_count = nullptr;
                us[arm] = time_us(args, n, scratch.p, s);
            }
        }
        if (us[1] > 0) std::printf("Q8_0 HC + Q8_1 warm graph T=%d full %.2f us gate6 %.2f us\n", n, us[0], us[1]);
    }
    // All 28 surveyed reads must rotate together, including the second
    // slice of a wide read. Only the five deployed reads get fitted weights.
    for (int width : {4, 6, 8, W}) for (int arm : {0, 1}) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaMemsetAsync(count.p, 0, gates * sizeof(*count.p), s));
        check(cudaStreamSynchronize(s));
        check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        for (int g = 0; g < gates; ++g) {
            for (int t = 0; t < W; ++t) {
                const int i = (g + (g < W ? t : W - t)) % W;
                args[t].R = input.p[i].r;
                args[t].bo_prev = input.p[i].bo;
                args[t].inj_prev = input.p[i].prev;
                const int pack = g - Gate6Set::survey_offset;
                args[t].gate6 = arm && pack >= 0 && pack < Gate6Set::count ? model.p : nullptr;
            }
            args[0].gate6_count = count.p + g;
            args[0].gate6_sample = mapped + g * (2 + LR + D);
            check(cudaMemsetAsync(counters.p, 0, N / 32 * sizeof(unsigned), s));
            fused_gr_read_multi(args, width, scratch.p, s);
        }
        check(cudaStreamEndCapture(s, &graph));
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int r = 0; r < 17; ++r) {
            check(cudaGraphLaunch(exec, s));
            check(cudaStreamSynchronize(s));
            const int row = ((r + 1) * width - 1) / 17 * 17;
            const int slot = row % width;
            for (int g = 0; g < gates; ++g) {
                const auto& x = samples[(g + (g < W ? slot : W - slot)) % W];
                if (captured[g].end != static_cast<unsigned>(row + 1)) return 3;
                for (int i = 0; i < LR + D; ++i) {
                    const float diff = i < LR ? captured[g].lo[i] - x.lo[i] : captured[g].xn[i-LR] - x.xn[i-LR];
                    if (!(std::abs(diff) <= 1e-4f)) {
                        std::fprintf(stderr, "misaligned graph sample gate=%d row=%d coordinate=%d\n", g, row, i);
                        return 3;
                    }
                }
            }
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    check(cudaStreamDestroy(s));
    check(cudaFreeHost(captured));
    std::printf("T=1..%d max abs error vs CPU full %.3g gate6 %.3g, Q8_1 byte exact, samples verified\n", W, worst[0], worst[1]);
}
