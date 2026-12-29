// src/kernels/native_dense_types_parity.cpp - round 0214: the dense GGUF tensor types of the new Unsloth Qwen3.8-Flash-Next
// quants (UD-IQ1_M .. UD-IQ4_XS) through native_mmvq, on the real shapes, against ggml's own dequantizer.
//
//     build/native_dense_types_parity [--bench]
//     build/native_dense_types_parity --wide-head model.gguf  (sm_86)
//
// Types: Q5_0, Q6_K, Q5_K, Q4_K, Q3_K, Q8_0, IQ4_NL, IQ4_XS, Q2_0 (the dense attention / SSM / shared-expert / head tensors
// and the token embedding of the files).  Each is quantized from random floats by ggml (an importance matrix of ones where
// the type needs one), then y = W x on the GPU (the engine's q8_1 activation, native_mmvq) is compared with a double
// reference built from ggml's to_float of the same blocks and the float x: the only difference is the activation rounding,
// so the relative L1 error must stay under 2e-2 (measured values are printed).  Also checked: ncols = 1..4 columns (the
// exact multi-column layout) against single-column calls, bit for bit, and a zero activation giving a zero output.
// --bench prints the single-column decode time of the type at 2560 x 8192 (a fused QKV-sized tensor), microseconds and GB/s.
// Exit 77 without a GPU.
#include "strata/kernels/q6_head.hpp"
#if STRATA_CUDA_Q6_HEAD
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/fused_gr.hpp"
#endif
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = strata::kernels;

namespace {
int g_fail = 0;

struct Case { const char* name; ggml_type t; int n_in; };

std::vector<uint8_t> make_weights(ggml_type t, int n_out, int n_in, int seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w((size_t) n_out * n_in);
    for (int r = 0; r < n_out; ++r) {
        const float scale = 0.02f * (0.5f + (float) (r % 7) / 7.0f);
        for (int c = 0; c < n_in; ++c) w[(size_t) r * n_in + c] = scale * nd(rng);
    }
    const std::vector<float> imatrix((size_t) n_in, 1.0f);
    std::vector<uint8_t> q((size_t) n_out * ggml_row_size(t, n_in));
    ggml_quantize_chunk(t, w.data(), q.data(), 0, n_out, n_in, ggml_quantize_requires_imatrix(t) ? imatrix.data() : nullptr);
    return q;
}

double rel(const std::vector<float>& a, const std::vector<double>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < a.size(); ++i) { n += std::fabs((double) a[i] - b[i]); d += std::fabs(b[i]); }
    return n / (d + 1e-30);
}

void run(const Case& c, int n_out, bool bench, cudaStream_t s, int NC = 4) {
    const int n_in = c.n_in;
    if (!K::native_mmvq_supported((int) c.t)) {
        std::printf("%-7s: native_mmvq_supported = false  FAIL\n", c.name);
        ++g_fail;
        return;
    }
    const auto w = make_weights(c.t, n_out, n_in, 17 + (int) c.t);
    const size_t row = ggml_row_size(c.t, n_in);
    // float reference from ggml's own dequantizer
    std::vector<float> wf((size_t) n_out * n_in);
    const auto* tr = ggml_get_type_traits(c.t);
    for (int r = 0; r < n_out; ++r) tr->to_float(w.data() + (size_t) r * row, wf.data() + (size_t) r * n_in, n_in);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NC * n_in);
    for (auto& v : x) v = nd(rng);
    std::fill(x.begin() + (size_t) (NC - 1) * n_in, x.end(), 0.0f);   // the last column: all zero
    std::vector<double> ref((size_t) NC * n_out);
    for (int j = 0; j < NC; ++j)
        for (int r = 0; r < n_out; ++r) {
            double acc = 0;
            for (int k = 0; k < n_in; ++k) acc += (double) wf[(size_t) r * n_in + k] * x[(size_t) j * n_in + k];
            ref[(size_t) j * n_out + r] = acc;
        }
    uint8_t* dw;
    float *dx, *dy;
    void* dxq;
    cudaMalloc((void**) &dw, w.size());
    cudaMalloc((void**) &dx, x.size() * 4);
    cudaMalloc((void**) &dy, (size_t) NC * n_out * 4);
    cudaMalloc(&dxq, K::native_q8_1_bytes(n_in, NC));
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    K::native_quantize_q8_1(dx, dxq, n_in, NC, s);
    std::vector<float> multi((size_t) NC * n_out), single((size_t) NC * n_out);
    K::native_mmvq((int) c.t, dw, dxq, dy, n_in, n_out, NC, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(multi.data(), dy, multi.size() * 4, cudaMemcpyDeviceToHost);
    for (int j = 0; j < NC; ++j)
        K::native_mmvq((int) c.t, dw, (const uint8_t*) dxq + (size_t) j * (n_in / 32) * 36, dy + (size_t) j * n_out, n_in, n_out, 1, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(single.data(), dy, single.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<float> m3(multi.begin(), multi.begin() + (size_t) (NC - 1) * n_out);
    std::vector<double> r3(ref.begin(), ref.begin() + (size_t) (NC - 1) * n_out);
    const double e = rel(m3, r3);
    const bool same = std::memcmp(multi.data(), single.data(), multi.size() * 4) == 0;
    double zmax = 0;
    for (int r = 0; r < n_out; ++r) zmax = std::max(zmax, (double) std::fabs(multi[(size_t) (NC - 1) * n_out + r]));
    const bool finite = std::all_of(multi.begin(), multi.end(), [](float v) { return std::isfinite(v); });
    const bool ok = e < 2e-2 && same && zmax == 0.0 && finite;
    std::printf("%-7s %6d x %-5d rel L1 vs ggml dequant %.2e  %d-col == 1-col bitwise: %s  zero column max %.1g  %s\n", c.name,
                n_out, n_in, e, NC, same ? "yes" : "NO", zmax, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
    if (bench) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        // a pool of copies past the last-level cache, so each call reads cold weights
        const int pool = std::max(2, (int) (((size_t) 400 << 20) / w.size()));
        uint8_t* dp;
        cudaMalloc((void**) &dp, (size_t) pool * w.size());
        for (int i = 0; i < pool; ++i) cudaMemcpy(dp + (size_t) i * w.size(), w.data(), w.size(), cudaMemcpyHostToDevice);
        std::vector<double> us;
        for (int rep = 0; rep < 7; ++rep) {
            for (int i = 0; i < 10; ++i) K::native_mmvq((int) c.t, dp + (size_t) (i % pool) * w.size(), dxq, dy, n_in, n_out, 1, s);
            cudaStreamSynchronize(s);
            double tot = 0;
            const int it = 100;
            for (int i = 0; i < it; ++i) {
                float ms = 0;
                cudaEventRecord(e0, s);
                K::native_mmvq((int) c.t, dp + (size_t) (i % pool) * w.size(), dxq, dy, n_in, n_out, 1, s);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms, e0, e1);
                tot += ms;
            }
            us.push_back(tot / it * 1e3);
        }
        std::sort(us.begin(), us.end());
        std::printf("BENCH %-7s %5d x %-5d decode (1 col): median %.1f us, %.0f GB/s\n", c.name, n_out, n_in, us[3],
                    (double) w.size() / us[3] / 1e3);
        cudaFree(dp);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dxq);
}

#if STRATA_CUDA_Q6_HEAD
// The full vocabulary is larger than L2. Compare both projection paths to
// independent single-row calls and time packing plus projection on each.
void wide_head(const char* path, cudaStream_t s) {
    constexpr int in = 2560, out = 248320, type = GGML_TYPE_Q6_K, out_in = 6144;
    constexpr int max_cols = K::kWindowMaxT, chunk = K::kFusedGrMaxT;
    const auto model = strata::GgufModel::open(path);
    size_t shard = 0;
    const auto* t = model.find("output.weight", &shard);
    if (!t || t->type != type || t->shape != std::vector<uint64_t>{in, out} || !model.in_bounds(*t, shard))
        throw std::runtime_error("expected a complete Q6_K output.weight, 248320 x 2560");
    const size_t bytes = strata::tensor_payload_bytes(*t);
    auto check = [](cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); };
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(max_cols * out_in), ref(max_cols * out), got(max_cols * out);
    for (auto& v : x) v = nd(rng);
    uint8_t *w, *q;
    float *dx, *y;
    void* scratch;
    check(cudaMalloc((void**) &w, bytes));
    check(cudaMalloc((void**) &q, K::native_q8_1_bytes(out_in, max_cols)));
    check(cudaMalloc((void**) &dx, x.size() * sizeof(float)));
    check(cudaMalloc((void**) &y, ref.size() * sizeof(float)));
    check(cudaMalloc(&scratch, std::max(x.size() * sizeof(float), K::native_q8_1_il_bytes(in, chunk))));
    check(cudaMemcpy(w, model.shard(shard).tensor_data(*t), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));

    const size_t stride = K::native_q8_1_bytes(in);
    for (int j = 0; j < max_cols; ++j) {
        K::native_quantize_q8_1(dx + j * in, q, in, 1, s);
        K::native_mmvq(type, w, q, y + j * out, in, out, 1, s);
    }
    check(cudaStreamSynchronize(s));
    check(cudaMemcpy(ref.data(), y, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (!std::all_of(ref.begin(), ref.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("non-finite single-column result");
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::printf("Q6_K %d x %d, %zu bytes, B6 rows mode %d, timings include Q8_1 conversion\n",
                out, in, bytes, K::native_mmvq_b6_rows());
    for (int cols = 5; cols <= max_cols; ++cols) {
        auto launch = [&](bool wide) {
            for (int j = 0; j < cols; j += chunk) {
                const int n = std::min(chunk, cols - j);
                K::native_quantize_q8_1(dx + j * in, wide ? q + j * stride : q, in, n, s);
                if (wide) continue;
                if (K::native_mmvq_il_supported(type, n, out)) {
                    if (n >= 2) K::native_q8_1_interleave(q, scratch, in, n, s);
                    K::native_mmvq_il(type, w, q, scratch, y + j * out, in, out, n, s);
                } else K::native_mmvq(type, w, q, y + j * out, in, out, n, s);
            }
            if (wide) K::q6_head(w, q, scratch, y, cols, s);
        };
        const size_t size = cols * out * sizeof(float);
        for (bool wide : {false, true}) {
            check(cudaMemsetAsync(y, 0xff, size, s));
            launch(wide);
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy(got.data(), y, size, cudaMemcpyDeviceToHost));
            if (std::memcmp(ref.data(), got.data(), size)) {
                std::printf("FAIL T=%d %s vs single-column\n", cols, wide ? "wide" : "stock");
                ++g_fail;
            }
        }
        // Alternate first position to reduce clock and load drift.
        std::vector<float> us[2];
        for (int i = 0; i < 11; ++i) for (int j = 0; j < 2; ++j) {
            const int mode = (i + j) % 2;
            check(cudaEventRecord(start, s));
            launch(mode);
            check(cudaEventRecord(stop, s));
            check(cudaEventSynchronize(stop));
            float ms;
            check(cudaEventElapsedTime(&ms, start, stop));
            us[mode].push_back(1000 * ms);
        }
        for (auto& times : us) std::sort(times.begin(), times.end());
        std::printf("T=%d %d logits, median us stock %.1f wide %.1f\n", cols, cols * out, us[0][5], us[1][5]);
    }
    cudaEventDestroy(start); cudaEventDestroy(stop);
    // Test raw mixer strides before the in-place conversion. The draft
    // prefix exercises the partial final tile. Check each column against
    // its singleton reference, including the unwritten tail.
    for (int j = 0; j < max_cols; ++j)
        K::native_quantize_q8_1(dx + j * in, q + j * stride, in, 1, s);
    check(cudaStreamSynchronize(s));
    for (int rows : {6144, 10240, 12288, out, 106299}) {
        const bool draft = rows == 106299, mixer = !draft && rows != out;
        const auto layout = draft ? K::Q6HeadLayout::StripedDraft : K::Q6HeadLayout::Striped;
        if (draft) check(cudaMemcpy(w, model.shard(shard).tensor_data(*t), rows * (bytes / out), cudaMemcpyHostToDevice));
        if (!mixer && !K::q6_head_stripe(w, 0, type, in, rows, layout))
            throw std::runtime_error("Q6_K conversion declined");
        for (int cols = 1; cols <= (draft ? 4 : max_cols); ++cols) {
            const size_t count = (size_t) cols * rows;
            check(cudaMemsetAsync(y, 0xff, ref.size() * sizeof(float), s));
            if (mixer) {
                const bool ran = K::q6_mixer(type, w, q, scratch, y, rows, cols, s);
                if (ran != (cols >= 2 && (cols != 3 || rows == 12288)))
                    throw std::runtime_error("wrong Q6_K mixer window");
                if (!ran) continue;
            } else K::q6_head(w, q, cols == 1 ? nullptr : scratch, y, cols, s, layout);
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy(got.data(), y, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int j = 0; j < cols; ++j)
                if (std::memcmp(ref.data() + j * out, got.data() + j * rows, rows * sizeof(float))) {
                    std::printf("FAIL Q6_K rows=%d T=%d column=%d\n", rows, cols, j);
                    ++g_fail;
                }
            const auto* tail = reinterpret_cast<const uint8_t*>(got.data() + count);
            if (!std::all_of(tail, tail + (got.size() - count) * sizeof(float), [](uint8_t b) { return b == 0xff; }))
                throw std::runtime_error("Q6_K projection wrote outside its columns");
        }
    }
    // Reuse the head buffers to check each available raw mixer shape and
    // format, including both GDN and QSA output projections.
    bool seen[5][6] = {};
    const char* keys[] = {"attn_gate.weight", "attn_qkv.weight", "attn_q.weight", "ssm_out.weight", "attn_output.weight",
                          "ffn_down_shexp.weight"};
    constexpr int sizes[] = {6144, 10240, 12288, in, in, in};
    for (int layer = 0; layer < 48; ++layer) for (int i = 0; i < 6; ++i) {
        const auto* a = model.find("blk." + std::to_string(layer) + "." + keys[i], &shard);
        const bool shared = i == 5, output = i == 3 || i == 4;
        if (!a) continue;
        const bool iq4 = a->type == GGML_TYPE_IQ4_XS;
        const bool k45 = a->type == GGML_TYPE_Q4_K || a->type == GGML_TYPE_Q5_K;
        if (shared ? a->type != GGML_TYPE_IQ4_NL : output ? a->type != type : !iq4 && !k45) continue;
        const int rows = sizes[i], width = shared ? 640 : output ? out_in : in;
        const int f = shared ? 4 : iq4 ? 3 : a->type - GGML_TYPE_Q4_K;
        if (seen[f][i] || a->shape != std::vector<uint64_t>{(uint64_t) width, (uint64_t) rows}) continue;
        if (!model.in_bounds(*a, shard)) throw std::runtime_error("incomplete mixer matrix");
        seen[f][i] = true;
        check(cudaMemcpy(w, model.shard(shard).tensor_data(*a), strata::tensor_payload_bytes(*a), cudaMemcpyHostToDevice));
        K::native_quantize_q8_1(dx, q, width, max_cols, s);
        for (int j = 0; j < max_cols; ++j)
            K::native_mmvq(a->type, w, q + j * K::native_q8_1_bytes(width), y + j * rows, width, rows, 1, s);
        const size_t full = (size_t) max_cols * rows;
        check(cudaStreamSynchronize(s));
        check(cudaMemcpy(ref.data(), y, full * sizeof(float), cudaMemcpyDeviceToHost));
        for (int cols = 1; cols <= max_cols; ++cols) {
            check(cudaMemsetAsync(y, 0xff, full * sizeof(float), s));
            bool ran;
            if (shared) ran = K::iq4_shared_down(a->type, w, q, y, width, rows, cols, s);
            else if (output) ran = K::q6_output(a->type, w, q, scratch, y, cols, s);
            else if (iq4) ran = K::iq4_mixer(a->type, w, q, scratch, y, rows, cols, s);
            else ran = K::native_k_mixer(a->type, w, q, scratch, y, rows, cols, s);
            if (ran != (shared || cols >= 2)) throw std::runtime_error("wrong mixer window");
            check(cudaStreamSynchronize(s));
            check(cudaMemcpy(got.data(), y, full * sizeof(float), cudaMemcpyDeviceToHost));
            const size_t count = ran ? (size_t) cols * rows : 0;
            if (std::memcmp(ref.data(), got.data(), count * sizeof(float)))
                throw std::runtime_error("mixer differs from singleton projections");
            const auto* p = reinterpret_cast<const uint8_t*>(got.data());
            if (!std::all_of(p + count * sizeof(float), p + full * sizeof(float), [](uint8_t b) { return b == 0xff; }))
                throw std::runtime_error("mixer wrote outside its columns");
        }
    }
    cudaFree(w); cudaFree(q); cudaFree(scratch); cudaFree(dx); cudaFree(y);
}
#endif
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool bench = false, head = false;
    for (int i = 1; i < argc; ++i) {
        bench = bench || std::string(argv[i]) == "--bench";
        head = head || std::string(argv[i]) == "--head";
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no GPU: skipped\n"); return 77; }
    cudaStream_t s;
    cudaStreamCreate(&s);
    if (argc >= 2 && std::string(argv[1]) == "--wide-head") {
        if (argc != 3) { std::fprintf(stderr, "usage: %s --wide-head model.gguf\n", argv[0]); return 1; }
#if STRATA_CUDA_Q6_HEAD
        if (!K::q6_head_supported(0, GGML_TYPE_Q6_K, 2560, 248320)) {
            std::printf("requires sm_86 and an unpacked Q6_K head: skipped\n");
            return 77;
        }
        try { wide_head(argv[2], s); }
        catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
        cudaStreamDestroy(s);
        std::printf("native_dense_types_parity --wide-head: %d bitwise failures\n", g_fail);
        return g_fail ? 1 : 0;
#else
        std::printf("requires CUDA: skipped\n");
        return 77;
#endif
    }
    if (head) {   // --head: the output head's real shape (2560 x 248,320, the head types of the Flash-Next files) at 1 to 8 columns (a verify window's rows), #6030
        const Case heads[] = {{"Q8_0", GGML_TYPE_Q8_0, 2560}, {"Q5_K", GGML_TYPE_Q5_K, 2560}, {"Q6_K", GGML_TYPE_Q6_K, 2560}};
        for (const Case& c : heads)
            for (int nc : {2, 5, 8}) run(c, 248320, false, s, nc);
        std::printf("native_dense_types_parity --head: %d failures\n", g_fail);
        return g_fail ? 1 : 0;
    }
    // n_in 2560 is the model width (a multiple of 256 and 64); the down-shaped tensors run at 640 (32-block types only) and 2048
    const Case cases[] = {{"Q5_0", GGML_TYPE_Q5_0, 2560}, {"Q6_K", GGML_TYPE_Q6_K, 2560}, {"Q5_K", GGML_TYPE_Q5_K, 2560},
                          {"Q4_K", GGML_TYPE_Q4_K, 2560}, {"Q3_K", GGML_TYPE_Q3_K, 2560}, {"Q8_0", GGML_TYPE_Q8_0, 2560},
                          {"IQ4_NL", GGML_TYPE_IQ4_NL, 2560}, {"IQ4_XS", GGML_TYPE_IQ4_XS, 2560}, {"Q2_0", GGML_TYPE_Q2_0, 2560}};
    for (const Case& c : cases) run(c, bench ? 8192 : 1024, bench, s);
    const Case narrow[] = {{"Q5_0", GGML_TYPE_Q5_0, 640}, {"Q8_0", GGML_TYPE_Q8_0, 640}, {"IQ4_NL", GGML_TYPE_IQ4_NL, 640},
                           {"Q2_0", GGML_TYPE_Q2_0, 640}, {"Q6_K", GGML_TYPE_Q6_K, 2048}, {"Q5_K", GGML_TYPE_Q5_K, 2048}};
    for (const Case& c : narrow) run(c, 2560, false, s);
    std::printf("native_dense_types_parity: %d failures\n", g_fail);
    return g_fail ? 1 : 0;
}
