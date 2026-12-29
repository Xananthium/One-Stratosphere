// Exact native expert rows for AVX-512 VNNI CPUs with slow gathers. Keep this unit free of
// VBMI and VPOPCNTDQ. Only the codebooks are packed here, never an expert or a model tensor.
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/expert.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

namespace strata::kernels::cpu {
namespace {

template <class T>
inline T load(const uint8_t* p) {
    T value;
    std::memcpy(&value, p, sizeof value);
    return value;
}

// Match iq_avx2.cpp's paired horizontal adds for the grouped kernels.
inline float grouped_hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(_mm_hadd_ps(s, s));
}

inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

// A grid entry fits one word: four nibbles (IQ3), or eight 2-bit indices (IQ2_S).
// Two registers hold 64 words. VPERMI2W uses the low six bits of 32 indices, and the
// remaining bits select among those results. The full tables occupy 512, 1024 and 2048 bytes.
template <int TY>
struct alignas(64) Grid {
    static constexpr int count = TY == 18 ? 256 : TY == 21 ? 512 : 1024;
    uint16_t words[count] = {};

    Grid() {
        for (int i = 0; i < count; ++i) {
            if constexpr (TY == 22) {
                for (int j = 0; j < 8; ++j)
                    words[i] |= ((iq2s_grid[i] >> (8 * j + 4)) & 3) << (2 * j);
            } else {
                const uint32_t values = TY == 18 ? iq3xxs_grid[i] : iq3s_grid[i];
                for (int j = 0; j < 4; ++j) {
                    const unsigned v = (values >> (8 * j)) & 255;
                    words[i] |= (TY == 18 ? v >> 3 : v) << (4 * j);
                }
            }
        }
    }

    inline __m512i lookup(const uint8_t* block, int part) const {
        const __m512i idx = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (block + 2 + 32 * part)));
        const __mmask32 b6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
        const __mmask32 b7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(128));
        auto pair = [&](int i) {
            const auto* p = words + 64 * i;
            return _mm512_permutex2var_epi16(_mm512_load_si512(p), idx, _mm512_load_si512(p + 32));
        };
        auto bank = [&](int i) {
            return _mm512_mask_blend_epi16(b7, _mm512_mask_blend_epi16(b6, pair(i), pair(i + 1)),
                                               _mm512_mask_blend_epi16(b6, pair(i + 2), pair(i + 3)));
        };
        if constexpr (TY == 18) {
            return bank(0);
        } else if constexpr (TY == 21) {
            return _mm512_mask_blend_epi16(load<uint32_t>(block + 66 + 4 * part), bank(0), bank(4));
        } else {
            const uint64_t high = load<uint64_t>(block + 66);
            const __mmask32 b8 = (__mmask32) _pext_u64(high, 0x5555555555555555ull);
            const __mmask32 b9 = (__mmask32) _pext_u64(high, 0xaaaaaaaaaaaaaaaaull);
            return _mm512_mask_blend_epi16(b9, _mm512_mask_blend_epi16(b8, bank(0), bank(4)),
                                               _mm512_mask_blend_epi16(b8, bank(8), bank(12)));
        }
    }
};

template <int TY>
const Grid<TY>& grid() {
    static const Grid<TY> table;   // after the caller's ISA check
    return table;
}

// IQ3_XXS has four seven-bit sign indices per dword. Insert the eighth (parity) bit
// using one nibble lookup on the XOR of each index's two nibbles.
inline __m256i signs_xxs(__m256i w) {
    const auto indices = _mm256_or_si256(
        _mm256_or_si256(_mm256_and_si256(w, _mm256_set1_epi32(127)),
                        _mm256_and_si256(_mm256_slli_epi32(w, 1), _mm256_set1_epi32(127 << 8))),
        _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32(w, 2), _mm256_set1_epi32(127 << 16)),
                        _mm256_and_si256(_mm256_slli_epi32(w, 3), _mm256_set1_epi32(127 << 24))));
    const auto parity = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const auto nibble = _mm256_and_si256(_mm256_xor_si256(indices, _mm256_srli_epi16(indices, 4)), _mm256_set1_epi8(15));
    return _mm256_or_si256(indices, _mm256_shuffle_epi8(parity, nibble));
}

template <int TY, int J>
inline __m512i magnitudes(__m512i packed) {
    if constexpr (TY == 22) {
        auto v = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(packed, J));
        v = _mm512_or_si512(v, _mm512_slli_epi32(v, 12));
        v = _mm512_and_si512(_mm512_or_si512(v, _mm512_slli_epi32(v, 6)), _mm512_set1_epi8(3));
        return _mm512_shuffle_epi8(_mm512_set1_epi32((43 << 16) | (25 << 8) | 8), v);
    } else {
        auto v = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(packed, J % 2));
        v = _mm512_and_si512(_mm512_or_si512(v, _mm512_slli_epi16(v, 4)), _mm512_set1_epi8(15));
        if constexpr (TY == 21) return v;
        const auto lut = _mm512_broadcast_i32x4(_mm_setr_epi8(4, 12, 20, 28, 36, 44, 52, 62, 0, 0, 0, 0, 0, 0, 0, 0));
        return _mm512_shuffle_epi8(lut, v);
    }
}

inline __m512i iq4_pair(const uint8_t* a, const uint8_t* b) {
    const auto bits = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) a)),
                                              _mm_loadu_si128((const __m128i*) b), 1);
    const auto both = _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 1, 0, 1, 2, 3, 2, 3), _mm512_castsi256_si512(bits));
    const auto nib = _mm512_mask_srli_epi16(both, 0xff00ff00, both, 4);
    const auto lut = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
    return _mm512_shuffle_epi8(lut, _mm512_and_si512(nib, _mm512_set1_epi8(15)));
}

template <>
struct Grid<23> {};   // IQ4_XS uses the same nibble table as IQ4_NL.

template <int TY, int J, int NT>
inline void chunk(__m512i packed, __m256i signs, __m256i scales, const block_q8_K* const* y, int i, __m512i (&acc)[NT]) {
    const auto g = magnitudes<TY, J>(packed);
    const auto mask = _cvtu64_mask64(_mm256_extract_epi64(signs, J));
    // One scale per 16 (IQ2_S) or 32 (IQ3) weights, applied after each pair of byte products.
    constexpr int step = TY == 22 ? 4 : 2;
    constexpr auto splat = [](int n) { return (long long) (J * step + n * step / 4) * 0x0001000100010001ll; };
    const auto idx = _mm512_setr_epi64(splat(0), splat(0), splat(1), splat(1), splat(2), splat(2), splat(3), splat(3));
    const auto sc = _mm512_permutexvar_epi16(idx, _mm512_castsi256_si512(scales));
    for (int t = 0; t < NT; ++t) {
        const auto a = _mm512_loadu_si512(y[t][i].qs + 64 * J);
        const auto s = _mm512_mask_sub_epi8(a, mask, _mm512_setzero_si512(), a);
        acc[t] = _mm512_dpwssd_epi32(acc[t], _mm512_maddubs_epi16(g, s), sc);
    }
}

template <int TY, int NT>
inline void dot(const uint8_t* row, int nb, const block_q8_K* const* y, float* res, const Grid<TY>& table, int pf, bool grouped) {
    constexpr float K = TY == 18 ? .25f : TY == 22 ? .125f : 1.f;
    __m256 sums[NT] = {};
    for (int i = 0; i < nb; ++i) {
        const auto* b = row + (size_t) i * (TY == 18 ? 98 : TY == 21 ? 110 : TY == 22 ? 82 : 136);
        if (pf > 0) {
            _mm_prefetch((const char*) b + pf, _MM_HINT_T0);
            _mm_prefetch((const char*) b + pf + 64, _MM_HINT_T0);
        }
        __m512i acc[NT] = {};
        if constexpr (TY == 23) {
            const auto high = load<uint16_t>(b + 2);
            for (int j = 0; j < 4; ++j) {
                const auto* q = b + 8 + 32 * j;
                const auto weights = iq4_pair(q, q + 16);
                const auto mag = _mm512_abs_epi8(weights);
                const auto mask = _mm512_movepi8_mask(weights);
                const int h = high >> (4 * j), l = b[4 + j];
                const int s0 = ((l & 15) | ((h << 4) & 48)) - 32;
                const int s1 = ((l >> 4) | ((h << 2) & 48)) - 32;
                const auto sc = _mm512_mask_blend_epi16(0xffff0000, _mm512_set1_epi16(s0), _mm512_set1_epi16(s1));
                for (int t = 0; t < NT; ++t) {
                    const auto a = _mm512_loadu_si512(y[t][i].qs + 64 * j);
                    const auto s = _mm512_mask_sub_epi8(a, mask, _mm512_setzero_si512(), a);
                    acc[t] = _mm512_dpwssd_epi32(acc[t], _mm512_maddubs_epi16(mag, s), sc);
                }
            }
        } else {
            __m256i signs, scales;
            if constexpr (TY == 18) {
                const auto w = _mm256_loadu_si256((const __m256i*) (b + 66));
                signs = signs_xxs(w);
                scales = _mm256_castsi128_si256(_mm256_cvtepi32_epi16(_mm256_srli_epi32(w, 28)));
            } else {
                signs = _mm256_loadu_si256((const __m256i*) (b + (TY == 21 ? 74 : 34)));
                const auto bytes = TY == 21 ? _mm_cvtsi32_si128((int) load<uint32_t>(b + 106))
                                            : _mm_loadl_epi64((const __m128i*) (b + 74));
                const auto v = _mm256_cvtepu8_epi32(bytes);
                scales = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi32(v, 12)), _mm256_set1_epi16(15));
            }
            scales = _mm256_add_epi16(_mm256_slli_epi16(scales, 1), _mm256_set1_epi16(1));
            const auto lo = table.lookup(b, 0);
            chunk<TY, 0>(lo, signs, scales, y, i, acc);
            chunk<TY, 1>(lo, signs, scales, y, i, acc);
            const auto hi = TY == 22 ? lo : table.lookup(b, 1);
            chunk<TY, 2>(hi, signs, scales, y, i, acc);
            chunk<TY, 3>(hi, signs, scales, y, i, acc);
        }
        // Fold integers to eight lanes first. Grouped AVX2 applies K to the block scale,
        // whereas singleton arithmetic applies it only after the horizontal sum.
        const float d = _cvtsh_ss(load<uint16_t>(b));
        const float dx = grouped ? d * K : d;
        for (int t = 0; t < NT; ++t) {
            const auto v = _mm256_add_epi32(_mm512_castsi512_si256(acc[t]), _mm512_extracti64x4_epi64(acc[t], 1));
            sums[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(v), sums[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = grouped ? grouped_hsum8(sums[t]) : hsum8(sums[t]) * K;
}

template <int TY, int NT>
void gu_rows(const uint8_t* b, size_t rb, size_t up, int n, const void* const* act, float* const* ff, int r0, int r1, int pf, bool grouped) {
    const auto& table = grid<TY>();
    const block_q8_K* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_K*) act[t];
    for (int r = r0; r < r1; ++r) {
        float g[NT], u[NT];
        dot<TY, NT>(b + rb * r, n / QK_K, y, g, table, pf, grouped);
        dot<TY, NT>(b + rb * r + up, n / QK_K, y, u, table, pf, grouped);
        for (int t = 0; t < NT; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
    }
}

// IQ4_NL has two 32-value Q8_0 blocks per vector. Expand each pair of scales to eight
// lanes apiece and keep the reference's even and odd accumulators in the two halves.
template <class Block>
inline __m512 pair_scales(const Block* x) {
    const auto h = _mm_insert_epi16(_mm_cvtsi32_si128(x[0].d), x[1].d, 1);
    const auto idx = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    return _mm512_permutexvar_ps(idx, _mm512_castps128_ps512(_mm_cvtph_ps(h)));
}

template <int NT, bool Grouped>
void down_rows(const uint8_t* w, size_t rb, int n, const void* const* hq, float* const* out, int r0, int r1) {
    const int pairs = n / 64;
    struct Pair { __m512i q; __m512 d; };
    Pair y[FF / 64][NT];
    for (int i = 0; i < pairs; ++i) {
        for (int t = 0; t < NT; ++t) {
            const auto* p = (const block_q8_0*) hq[t] + 2 * i;
            const auto lo = _mm256_loadu_si256((const __m256i*) p[0].qs);
            const auto hi = _mm256_loadu_si256((const __m256i*) p[1].qs);
            y[i][t] = {_mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1), pair_scales(p)};
        }
    }
    for (int r = r0; r < r1; ++r) {
        __m512 sums[NT] = {};
        __m256 ordered[NT] = {};
        const auto* x = (const block_iq4_nl*) (w + r * rb);
        for (int i = 0; i < pairs; ++i) {
            const auto weights = iq4_pair(x[2 * i].qs, x[2 * i + 1].qs);
            const auto mag = _mm512_abs_epi8(weights);
            const auto mask = _mm512_movepi8_mask(weights);
            const auto dx = pair_scales(x + 2 * i);
            for (int t = 0; t < NT; ++t) {
                const auto a = y[i][t].q;
                const auto s = _mm512_mask_sub_epi8(a, mask, _mm512_setzero_si512(), a);
                // The reference maddubs cannot saturate: 2 * 127 * 128 < 32768.
                const auto dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, s);
                const auto d = _mm512_mul_ps(dx, y[i][t].d);
                const auto p = _mm512_cvtepi32_ps(dot);
                if constexpr (Grouped) {
                    // One accumulator across *all* blocks in order, as in the AVX2 grouped dot.
                    ordered[t] = _mm256_fmadd_ps(_mm512_castps512_ps256(d), _mm512_castps512_ps256(p), ordered[t]);
                    ordered[t] = _mm256_fmadd_ps(_mm512_extractf32x8_ps(d, 1), _mm512_extractf32x8_ps(p, 1), ordered[t]);
                } else {
                    sums[t] = _mm512_fmadd_ps(d, p, sums[t]);
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            if constexpr (Grouped) out[t][r] = grouped_hsum8(ordered[t]);
            else out[t][r] = hsum8(_mm256_add_ps(_mm512_castps512_ps256(sums[t]), _mm512_extractf32x8_ps(sums[t], 1)));
        }
    }
}

template <class Run>
void dispatch(int nt, Run run) {
    switch (nt) {
        case 1: run.template operator()<1>(); break;
        case 2: run.template operator()<2>(); break;
        case 3: run.template operator()<3>(); break;
        case 4: run.template operator()<4>(); break;
        case 5: run.template operator()<5>(); break;
        case 6: run.template operator()<6>(); break;
        case 7: run.template operator()<7>(); break;
        case 8: run.template operator()<8>(); break;
    }
    static_assert(MAXT == 8);
}

}  // namespace

void iq_vnni_gu_rows(int type, const uint8_t* b, size_t rb, size_t up, int n, const void* const* act, int nt,
                     float* const* ff, int r0, int r1, bool grouped) {
    static const int pf = [] {
        const char* v = std::getenv("STRATA_IQ_PREFETCH");
        return v ? std::atoi(v) : 2048;
    }();
    dispatch(nt, [&]<int NT> {
        switch (type) {
            case 18: gu_rows<18, NT>(b, rb, up, n, act, ff, r0, r1, pf, grouped); break;
            case 21: gu_rows<21, NT>(b, rb, up, n, act, ff, r0, r1, pf, grouped); break;
            case 22: gu_rows<22, NT>(b, rb, up, n, act, ff, r0, r1, pf, grouped); break;
            case 23: gu_rows<23, NT>(b, rb, up, n, act, ff, r0, r1, pf, grouped); break;
        }
    });
}

void iq_vnni_down_rows(const uint8_t* w, size_t rb, int n, const void* const* hq, int nt, float* const* out, int r0, int r1, bool grouped) {
    dispatch(nt, [&]<int NT> {
        if (grouped) down_rows<NT, true>(w, rb, n, hq, out, r0, r1);
        else down_rows<NT, false>(w, rb, n, hq, out, r0, r1);
    });
}

}  // namespace strata::kernels::cpu
