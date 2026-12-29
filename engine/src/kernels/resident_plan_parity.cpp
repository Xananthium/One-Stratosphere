// src/kernels/resident_plan_parity.cpp - the verify window's device-built expert plan (#783 PR-e: the parallel
// grouping and the prefix scan that replaced thread 0's serial pass) against a host replay of its contract:
// distinct experts in routing order, each with its entries ascending, `ptr[g]` = the expert's slot, counts / start /
// dst / tok / start2 in the host pool's layout.
//
// n = 1..kVerifyMaxT x 10 entries, ids drawn from pools of 3..512 experts so
// duplicates run from "every entry the same expert" to "all distinct", with and without a slot table (`slot_off`).
// Both modes are run: with a `skip` word (ring when the plan was built, 0 when an expert was not resident - and
// then the plan is untouched) and without one (the all-resident graph: a non-resident expert gives an empty plan and
// sets *plan_err).
// The mixed-residency prefix is checked against the host dispatch's WindowRoutes. GPU, synthetic, no model.
#include "strata/core/window_routes.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
}  // namespace

int main() {
    const int K = 10, NE = 512;
    const long long capx = (long long) k::kVerifyMaxT * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const long long dst2_off = (ptr_off + 4 * capx + (capx + 1) + 1 + 1) & ~1ll;
    const size_t plan_words = (size_t) dst2_off + 2 * 64 + 16;
    std::mt19937 rng(783);
    const long long blob = 1337;
    uint8_t* const cache_base = reinterpret_cast<uint8_t*>(uintptr_t(0x40000000));   // never dereferenced

    int32_t *d_ids, *d_res, *d_plan;
    unsigned long long* d_off;
    uint32_t* d_skip;
    ck(cudaMalloc(&d_ids, capx * 4), "ids");
    ck(cudaMalloc(&d_res, NE * 4), "res");
    ck(cudaMalloc(&d_off, 1024 * 8), "off");
    ck(cudaMalloc(&d_plan, plan_words * 4), "plan");
    ck(cudaMalloc(&d_skip, 4), "skip");
    uint32_t* d_err = nullptr;
    ck(cudaMalloc(&d_err, 4), "err");

    std::vector<int32_t> res(NE);
    for (int e = 0; e < NE; ++e) res[e] = (e * 37 + 11) % 1000;      // distinct slots, not the identity
    std::vector<unsigned long long> off(1024);
    for (int s = 0; s < 1024; ++s) off[s] = (unsigned long long) s * (1ull << 24) + (s % 7) * 64;
    ck(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice), "res");
    ck(cudaMemcpy(d_off, off.data(), 1024 * 8, cudaMemcpyHostToDevice), "off");

    int cases = 0, bad = 0;
    for (int n = 1; n <= capx; ++n) {
        for (int variant = 0; variant < 4; ++variant) {
            const int pool = variant == 0 ? 3 : (variant == 1 ? 12 : (variant == 2 ? 40 : 512));
            std::vector<int32_t> ids(n);
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) ((rng() % pool) * (512 / pool));
            const bool use_off = (n + variant) % 2 == 1;
            ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids");

            // host replay
            std::vector<int32_t> counts = {0, n, 0}, start, dst(n), tok(n);
            std::vector<unsigned long long> ptr;
            std::vector<int> first_seen;     // group -> expert
            for (int i = 0; i < n; ++i) {
                int g = -1;
                for (size_t q = 0; q < first_seen.size(); ++q)
                    if (first_seen[q] == ids[i]) g = (int) q;
                if (g < 0) { first_seen.push_back(ids[i]); g = (int) first_seen.size() - 1; }
            }
            const int groups = (int) first_seen.size();
            counts[0] = groups;
            start.assign(groups + 1, 0);
            int pos = 0;
            for (int g = 0; g < groups; ++g) {
                start[g] = pos;
                ptr.push_back((unsigned long long) (uintptr_t) cache_base +
                              (use_off ? off[res[first_seen[g]]] : (unsigned long long) res[first_seen[g]] * (unsigned long long) blob));
                for (int i = 0; i < n; ++i)
                    if (ids[i] == first_seen[g]) { dst[pos] = i; tok[pos] = i / K; ++pos; }
            }
            start[groups] = n;

            for (int mode = 0; mode < 2; ++mode) {   // 0: general kernel with a skip word, 1: all resident
                ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill");
                ck(cudaMemset(d_skip, 0, 4), "skip0");
                ck(cudaMemset(d_err, 0, 4), "err0");
                k::resident_plan(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx,
                                 mode == 0 ? d_skip : nullptr, 7u, nullptr, d_err);
                ck(cudaDeviceSynchronize(), "sync");
                std::vector<int32_t> plan(plan_words);
                ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "plan");
                uint32_t skip = 0;
                ck(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost), "skipr");
                bool ok = mode == 1 || skip == 7u;
                ok = ok && std::memcmp(plan.data(), counts.data(), 3 * 4) == 0;
                ok = ok && std::memcmp(plan.data() + 4, start.data(), (size_t) (groups + 1) * 4) == 0;
                const int32_t* pdst = plan.data() + 4 + capx + 1;
                ok = ok && std::memcmp(pdst, dst.data(), (size_t) n * 4) == 0;
                ok = ok && std::memcmp(pdst + capx, tok.data(), (size_t) n * 4) == 0;
                ok = ok && std::memcmp(plan.data() + ptr_off, ptr.data(), (size_t) groups * 8) == 0;
                ok = ok && plan[(size_t) (ptr_off + 4 * capx)] == n;
                ++cases;
                if (!ok) {
                    std::printf("    *** n=%d pool=%d %s %s: the plan differs from the host replay ***\n", n, pool,
                                use_off ? "slot_off" : "blob", mode ? "all_resident" : "general");
                    ++bad;
                }
            }
        }
    }

    // a routed expert that is not resident: the general kernel leaves the plan alone and zeroes *skip
    {
        std::vector<int32_t> res2 = res;
        res2[5] = -1;
        ck(cudaMemcpy(d_res, res2.data(), NE * 4, cudaMemcpyHostToDevice), "res2");
        const int32_t ids[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
        ck(cudaMemcpy(d_ids, ids, sizeof ids, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill");
        const uint32_t seven = 7;
        ck(cudaMemcpy(d_skip, &seven, 4, cudaMemcpyHostToDevice), "skip7");
        k::resident_plan(d_ids, 10, K, d_res, NE, cache_base, nullptr, blob, d_plan, capx, d_skip, 7u, nullptr, d_err);
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<int32_t> plan(plan_words);
        ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "plan");
        uint32_t skip = 99;
        ck(cudaMemcpy(&skip, d_skip, 4, cudaMemcpyDeviceToHost), "skipr");
        bool untouched = true;
        for (int32_t w : plan) untouched = untouched && (uint32_t) w == 0xABABABABu;
        ++cases;
        if (skip != 0 || !untouched) {
            std::printf("    *** a non-resident expert: skip=%u untouched=%d (want 0 / 1) ***\n", skip, (int) untouched);
            ++bad;
        }
        k::resident_plan(d_ids, 10, K, d_res, NE, cache_base, nullptr, blob, d_plan, capx, nullptr, 0, nullptr, d_err);
        uint32_t err = 0;
        ck(cudaMemcpy(&err, d_err, 4, cudaMemcpyDeviceToHost), "err");
        ck(cudaMemcpy(plan.data(), d_plan, 3 * 4, cudaMemcpyDeviceToHost), "counts");
        ++cases;
        if (err != 1 || plan[0] || plan[1] || plan[2]) {
            std::printf("    *** all-resident miss: expected empty plan and plan_err ***\n");
            ++bad;
        }
    }

    // Exercise both block sizes, duplicates within and across rows, and a miss before the first hit.
    for (int e = 0; e < NE; e += 3) res[e] = -1;
    ck(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice), "mixed res");
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    unsigned long long* d_alias;
    const uint8_t** d_kv;
    int32_t* d_primary;
    int32_t *d_share, *d_kind;
    ck(cudaMalloc((void**)&d_kv, NE * sizeof(*d_kv)), "borrowed pointers");
    ck(cudaMalloc(&d_primary, NE * 4), "primary slots");
    ck(cudaMalloc(&d_alias, NE * 8), "alias");
    ck(cudaMalloc(&d_share, 4), "share");
    ck(cudaMalloc(&d_kind, (capx + 4) * 4), "kind");
    uint16_t *h_history, *d_history;
    ck(cudaMalloc(&d_history, capx * sizeof(uint16_t)), "route slab");
    ck(cudaMallocHost(&h_history, capx * sizeof(uint16_t)), "host routes");
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "route stream");
    std::vector<unsigned long long> alias(NE);
    struct Policy { int share, cap, tail; bool min1; int pins; };
    const Policy policies[] = {
        {0,16,0,true,1}, {1,16,0,false,1}, {1,16,0,true,1}, {256,16,0,false,1},
        {256,0,0,false,1}, {256,80,0,false,1}, {128,8,3,true,1}, {80,16,7,false,0},
        {128,2,0,false,2}, {256,8,4,true,2}, {31,1,1,true,2}, {255,16,10,true,1}
    };
#endif
    std::vector<int16_t> index(NE, -1);
    for (int rows = 1; rows <= k::kVerifyMaxT; ++rows) {
        const int n = rows * K;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        // Reuse one launch across changes in IDs and both expert maps.
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture routes");
        k::mapped_plan(d_ids, n, K, d_primary, NE, cache_base, d_off, blob, d_plan, capx,
                       nullptr, nullptr, 0, false, 0, nullptr, stream, d_kv, d_history);
        ck(cudaMemcpyAsync(h_history, d_history, n * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream), "history copy");
        ck(cudaStreamEndCapture(stream, &graph), "end routes");
        ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate routes");
#endif
        std::vector<int32_t> ids(n);
        for (int variant = 0; variant < 9; ++variant) {
            for (int i = 0; i < n; ++i) {
                switch (variant) {
                    case 0: ids[i] = 3 * i; break;                       // no hits
                    case 1: ids[i] = 3 * i + 1; break;                   // all distinct hits
                    case 2: ids[i] = 1; break;                           // one group
                    case 3: ids[i] = i % 7; break;                       // repeated hits and misses
                    case 4: ids[i] = (int32_t) (rng() % NE); break;
                    case 5: ids[i] = i % 5 == 0 ? -1 : i % 5 == 1 ? NE : i % 13; break;
                    case 6: ids[i] = i == 0 || i == 9 || i == K ? 0 : i == 1 ? 3 : NE - 1; break;
                    case 7: ids[i] = i == 9 || i == K ? 3 : i % K == 4 ? 6 : i % 2 ? 1 : 2; break;
                    default: ids[i] = i % 3 == 0 ? INT32_MIN : i % 3 == 1 ? INT32_MAX : -1; break;
                }
            }
            const strata::core::WindowRoutes routes(ids.data(), rows, K, NE, index.data());
            for (bool use_off : {false, true}) {
                // Poison both buffers so even an out-of-prefix store (such as a miss writing dst) fails.
                std::vector<int32_t> expected(plan_words), plan(plan_words);
                std::memset(expected.data(), 0xAB, plan_words * 4);
                int32_t *start = expected.data() + 4, *dst = start + capx + 1, *tok = dst + capx;
                int groups = 0, entries = 0;
                for (int q = 0; q < routes.count; ++q) {
                    const int first = routes.first[q], e = ids[first];
                    if (e < 0 || e >= NE || res[e] < 0) continue;
                    const unsigned long long ptr = (uintptr_t) cache_base + (use_off ? off[res[e]] : res[e] * blob);
                    std::memcpy(expected.data() + ptr_off + 2 * groups, &ptr, sizeof ptr);
                    start[groups++] = entries;
                    routes.emit(first, dst, tok, entries);
                }
                start[groups] = expected[ptr_off + 4 * capx] = entries;
                expected[0] = groups; expected[1] = entries; expected[2] = 0;
                ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "fill");
                ck(cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice), "ids");
                k::resident_prefix(d_ids, n, K, d_res, NE, cache_base, use_off ? d_off : nullptr, blob, d_plan, capx, nullptr);
                ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "prefix");
                ++cases;
                if (plan != expected) {
                    std::printf("    *** resident prefix differs: rows=%d variant=%d %s ***\n",
                                rows, variant, use_off ? "slot_off" : "blob");
                    ++bad;
                }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                // Move alternating hits to the supplemental table. A stale
                // second address for a permanent hit must never win.
                std::vector<int32_t> primary = res;
                std::vector<const uint8_t*> kv(NE, nullptr);
                for (int e = 0; e < NE; ++e) if (res[e] >= 0) {
                    uintptr_t ptr = (uintptr_t)cache_base + (use_off ? off[res[e]] : res[e] * blob);
                    if ((rows + e + variant) & 1) primary[e] = -1;
                    else ptr += 7;
                    kv[e] = (const uint8_t*)ptr;
                }
                ck(cudaMemcpy(d_kv, kv.data(), NE * sizeof(*d_kv), cudaMemcpyHostToDevice), "kv");
                ck(cudaMemcpy(d_primary, primary.data(), NE * 4, cudaMemcpyHostToDevice), "primary");
                if (use_off) {
                    ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "poison resident plan");
                    ck(cudaStreamSynchronize(nullptr), "publish maps");
                    ck(cudaGraphLaunch(exec, stream), "replay routes");
                    ck(cudaStreamSynchronize(stream), "retire routes");
                    ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "resident plan");
                    bool ok = plan == expected;
                    for (int i = 0; i < n; ++i) {
                        const int e = ids[i];
                        const bool hit = e >= 0 && e < NE && res[e] >= 0;
                        ok = ok && h_history[i] == (hit ? e : UINT16_MAX);
                    }
                    ++cases;
                    if (!ok) {
                        std::printf("    *** device-only replay differs: rows=%d variant=%d ***\n", rows, variant);
                        ++bad;
                    }
                }
                for (const Policy p : policies) {
                    // Mirror the host's WindowRoutes passes. Keep null aliases in the denominator.
                    for (int e = 0; e < NE; ++e)
                        alias[e] = p.pins && (p.pins == 1 || e % 2) ? 0x120000000ull + e * 16384ull : 0;
                    std::vector<int32_t> full = expected, kind(capx + 4, -999), actual = kind;
                    int nmiss = 0, skipped = 0;
                    for (int q = 0; q < routes.count; ++q) {
                        const int first = routes.first[q], e = ids[first];
                        int kd = -1;
                        if (e >= 0 && e < NE) {
                            if (res[e] >= 0) kd = 0;
                            else if (p.tail && routes.min_rank[q] >= p.tail) { kd = -2; ++skipped; }
                            else ++nmiss;
                        }
                        for (int i = first; i >= 0; i = routes.next[i]) kind[2 + i] = kd;
                    }
                    int m = nmiss * p.share / 256;
                    if (!m && p.share && p.min1 && nmiss >= 2) m = 1;
                    int rank = 0, fetched = 0, rows_out = entries;
                    int32_t* start2 = full.data() + ptr_off + 4 * capx;
                    int32_t* dst_full = full.data() + 4 + capx + 1;
                    for (int q = 0; q < routes.count; ++q) {
                        const int first = routes.first[q], e = ids[first];
                        if (kind[2 + first] != -1 || e < 0 || e >= NE) continue;
                        if (rank++ < nmiss - m || fetched >= p.cap || fetched >= 64 || !alias[e]) continue;
                        for (int i = first; i >= 0; i = routes.next[i]) kind[2 + i] = 1;
                        std::memcpy(full.data() + ptr_off + 2 * (capx + fetched), &alias[e], 8);
                        std::memset(full.data() + dst2_off + 2 * fetched, 0, 8);
                        start2[fetched++] = rows_out;
                        routes.emit(first, dst_full, dst_full + capx, rows_out);
                    }
                    start2[fetched] = full[1] = rows_out;
                    kind[0] = full[2] = fetched;
                    kind[1] = skipped;
                    ck(cudaMemcpy(d_kind, actual.data(), actual.size() * 4, cudaMemcpyHostToDevice), "poison kind");
                    ck(cudaMemcpy(d_alias, alias.data(), NE * 8, cudaMemcpyHostToDevice), "alias");
                    ck(cudaMemcpy(d_share, &p.share, 4, cudaMemcpyHostToDevice), "share");
                    ck(cudaMemset(d_plan, 0xAB, plan_words * 4), "poison plan");
                    k::mapped_plan(d_ids, n, K, p.pins == 1 ? d_primary : d_res, NE, cache_base,
                                   use_off ? d_off : nullptr, blob, d_plan, capx, d_alias, d_share,
                                   p.cap, p.min1, p.tail, d_kind, nullptr, p.pins == 1 ? d_kv : nullptr);
                    ck(cudaMemcpy(plan.data(), d_plan, plan_words * 4, cudaMemcpyDeviceToHost), "mapped plan");
                    ck(cudaMemcpy(actual.data(), d_kind, actual.size() * 4, cudaMemcpyDeviceToHost), "kind");
                    ++cases;
                    if (plan != full || actual != kind) {
                        std::printf("    *** mapped plan=%d kind=%d rows=%d variant=%d off=%d share=%d cap=%d "
                                    "tail=%d min1=%d pins=%d ***\n", plan != full, actual != kind, rows, variant,
                                    use_off, p.share, p.cap, p.tail, p.min1, p.pins);
                        ++bad;
                    }
                }
#endif
            }
        }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        ck(cudaGraphExecDestroy(exec), "destroy route replay");
        ck(cudaGraphDestroy(graph), "destroy route graph");
#endif
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    ck(cudaStreamDestroy(stream), "destroy route stream");
    ck(cudaFreeHost(h_history), "free host routes");
    ck(cudaFree(d_history), "free route slab");
#endif

    std::printf("resident_plan: %d cases, %d failures\n", cases, bad);
    if (bad) return 1;
    std::printf("resident_plan_parity OK\n");
    return 0;
}
