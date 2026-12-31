// STRATA_SELECT_TWO_PASS (qsa_two_pass.hpp) against today's prompt scorer, GPU, synthetic, no model: for prompt
// chunks of 256 queries at depths from 2K to 256K and several kinds of keys (normal, indexer-like, wide magnitudes,
// small integers with exact ties, near-duplicate and duplicate keys), qsa_block_topk over the two-pass row must return
// exactly the ids it returns over qsa_block_scores_tc's row, every scored-again block must hold today's score bit for
// bit, and every kept single-pass score must lie inside its bound (qsa_two_pass_check's counters).  Then, for the
// larger cases, the time of each scorer (one synthetic run, not a benchmark).  Needs CUDA sm_80+ (77 = skipped
// otherwise, and on HIP).  The paged cases compare fragmented slot storage against the same keys in logical order.
// With STRATA_SELECT_GEOMETRY=1, clustered pages must actually skip work and ties must survive the page test.
// --learned exercises approximate selection separately. Only the rotating audit tile must match the reference.
#include "strata/core/slot_blocks.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace tp = strata::kernels::two_pass;

namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}

enum Kind { kNormal, kIndexer, kWide, kSmall, kNear, kDup, kTied, kCluster, kVeto, kEqual, kCollision, kLearned, kKinds };
const char* kKindName[kKinds] = {"normal", "indexer-like", "wide magnitudes", "small integers", "near-duplicate keys",
                                 "duplicate keys", "three repeated keys", "clustered pages", "one query veto", "all equal",
                                 "bucket collision", "learned pages"};

struct Case { int64_t ctx, queries; Kind kind; bool time; bool paged = false; };

constexpr int kAuditRows = 16;
bool check_learned(int batch, bool shifted, int64_t first, int64_t nq, int64_t cap, const std::vector<int32_t>& steps,
                   const int32_t* ref_ids, const int32_t* two_ids) {
    std::vector<int32_t> ref(kAuditRows * cap), ids(nq * cap);
    ck(cudaMemcpy(ref.data(), ref_ids, ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(ids.data(), two_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* row = ids.data() + i * cap;
        const int32_t* st = steps.data() + i * k::kStepCount;
        const int width = st[k::kStepWidth];
        for (int j = 0; j < width; ++j) {
            if (row[j] < 0 || row[j] >= st[k::kStepNKv] || (j && row[j] <= row[j - 1])) {
                std::fprintf(stderr, "FAIL: learned batch %d row %lld invalid ID at %d\n", batch, (long long) i, j);
                return false;
            }
        }
        if (i >= first && i < first + kAuditRows && !std::equal(row, row + width, ref.data() + (i - first) * cap)) {
            std::fprintf(stderr, "FAIL: learned batch %d audit row %lld differs from 3xTF32\n", batch, (long long) i);
            return false;
        }
    }
    unsigned long long st[tp::kStatCount];
    if (!k::qsa_two_pass_stats(st, true, nullptr)) { std::fprintf(stderr, "FAIL: learned counters\n"); return false; }
    const bool ok = st[tp::kLearnCalls] == 1 && st[tp::kLearnCells] == (unsigned long long) ref.size() &&
                    st[tp::kLearnMissed] <= st[tp::kLearnCells] && (!shifted || (st[tp::kLearnCorrected] > 0 && !st[tp::kLearnMissed])) &&
                    (batch == 0 || batch == 8 || (st[tp::kLearnSkipped] > 0 && st[tp::kLearnAudited] > 0)) &&
                    st[tp::kGeoReject] == 0 && st[tp::kStFullTiles] == 0 && st[tp::kFinalQueries] == (unsigned long long) nq;
    std::printf("%s learned batch %d audit tile %lld: calls %llu, skipped %llu, audited %llu, missed %llu of %llu cells, "
                "recovered %llu, geometric rejects %llu, full tiles %llu, compact rows %llu\n",
                ok ? "ok  " : "FAIL", batch, (long long) first / kAuditRows, st[tp::kLearnCalls], st[tp::kLearnSkipped],
                st[tp::kLearnAudited], st[tp::kLearnMissed], st[tp::kLearnCells], st[tp::kLearnCorrected], st[tp::kGeoReject],
                st[tp::kStFullTiles], st[tp::kFinalQueries]);
    return ok;
}

// stride: the score row's stride in blocks; 0 = the case's own (ctx / 4 + 2), else the engine's (--max-context 262144:
// 65,538, so qsa_block_topk takes the engine's dispatch on this card)
bool run(const Case& c, int64_t stride, bool benchmark = false) {
    const auto s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim, H = s.idx_n_head, own = c.ctx / s.idx_block + 2;
    const int64_t max_blocks = stride > own ? stride : own;
    const int64_t nq = c.queries, nq_cap = 256, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng(77001 + (unsigned) c.ctx + 13 * (unsigned) c.queries + 1009 * (unsigned) c.kind);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> small(-3, 3), expo(-16, 16), coin(0, 9);
    std::vector<float> pooled((size_t) (max_blocks * D)), dead((size_t) D), q((size_t) (nq * H * D));
    const bool clustered = c.kind == kCluster || c.kind == kVeto;
    const bool learned = c.kind == kLearned;
    std::vector<float> axis((size_t) D);
    if (clustered) for (auto& v : axis) v = nd(rng);
    auto unit = [&](float* v, int n, float norm) {
        double ss = 0;
        for (int i = 0; i < n; ++i) ss += (double) v[i] * v[i];
        const float f = ss > 0 ? (float) (norm / std::sqrt(ss)) : 0.f;
        for (int i = 0; i < n; ++i) v[i] *= f;
    };
    for (int64_t b = 0; b < max_blocks; ++b) {
        float* kb = pooled.data() + b * D;
        if (c.kind == kIndexer) {   // the mean of 4 RMS-normed cell keys, as the indexer pools them
            for (int i = 0; i < D; ++i) kb[i] = 0.f;
            for (int cell = 0; cell < 4; ++cell) {
                float ck_[128];
                for (int i = 0; i < D; ++i) ck_[i] = nd(rng);
                unit(ck_, (int) D, std::sqrt((float) D));
                for (int i = 0; i < D; ++i) kb[i] += 0.25f * ck_[i];
            }
        } else if (clustered) {
            // Shift the two strong directions each 32 pages so every residue has witnesses for both.
            // Vary strength by page to keep the band narrow, and perturb keys within each page.
            const int64_t page = b / 32, phase = (page + page / 32) % 8;
            const float gain = (1.f + (float) page / 1024.f) * (phase == 0 ? 1.f : phase == 1 ? -1.f : 0.1f);
            for (int i = 0; i < D; ++i) kb[i] = gain * axis[i] + 0.001f * nd(rng);
        } else if (c.kind == kEqual) {
            std::fill_n(kb, D, 1.f);
        } else if (c.kind == kCollision) {
            // Width 2051 needs 17 pages. Page 33 collides with page 1 or 0 in both old bucket layouts.
            const int64_t page = b / tp::kGeometryPageBlocks;
            if (page < 16 || page == 33) kb[0] = 1.f;  // all other components and pages are zero
        } else if (learned) {
            // Two dispersed sets of 64 pages. The second has weak anchors even after the query shifts.
            // Large orthogonal variation makes every geometric lower bound zero.
            const int64_t page = b / tp::kGeometryPageBlocks;
            const float gain = 3.f + (float) (rng() % 2048) / 1024.f;
            if (page % 8 == 0) kb[0] = gain;
            if (page % 8 == 4 && b % tp::kGeometryPageBlocks) kb[1] = gain;
            kb[2] = b % 2 ? 16.f : -16.f;
            for (int j = 3; j < D; ++j) kb[j] = nd(rng);
        } else if (c.kind == kNear && b > 0 && coin(rng) < 5) {   // half the keys a hair from the one before
            for (int i = 0; i < D; ++i) kb[i] = kb[i - D] * (1.0f + 1e-6f * nd(rng));
        } else if (c.kind == kTied && b >= 3) {   // more ties at the cut-off than fit in the re-score lists
            std::copy_n(pooled.data() + (b % 3) * D, D, kb);
        } else if (c.kind == kDup && b >= 8 && coin(rng) < 5) {   // half the keys copies of an earlier one: exact ties
            const int64_t src = (int64_t) (rng() % (uint32_t) b);
            std::memcpy(kb, pooled.data() + src * D, (size_t) D * 4);
        } else {
            for (int i = 0; i < D; ++i) {
                if (c.kind == kWide) kb[i] = coin(rng) == 0 ? 0.f : std::ldexp(nd(rng), expo(rng));
                else if (c.kind == kSmall) kb[i] = (float) small(rng);
                else kb[i] = nd(rng);
            }
        }
    }
    if (c.kind != kCollision) for (auto& v : dead) v = c.kind == kEqual ? 1.f : nd(rng);
    for (int64_t i = 0; i < nq; ++i)
        for (int64_t h = 0; h < H; ++h) {
            float* qh = q.data() + (i * H + h) * D;
            if (c.kind == kIndexer) {   // RMS-normed, leaning towards a few keys (a peaked score row)
                for (int j = 0; j < D; ++j) qh[j] = nd(rng);
                for (int r = 0; r < 3; ++r) {
                    const float* kb = pooled.data() + (int64_t) (rng() % (uint32_t) (max_blocks - 2)) * D;
                    for (int j = 0; j < D; ++j) qh[j] += 0.5f * kb[j];
                }
                unit(qh, (int) D, std::sqrt((float) D));
            } else if (clustered) {
                // Alternate preferred directions by tile. In the veto case only row 15 of tile 0
                // needs the strongly negative pages, so a vote missing that row changes its top-k.
                const bool reverse = (i / 16) % 2 || (c.kind == kVeto && i == 15);
                const float scale = (reverse ? -1.f : 1.f) * (h == 3 ? -0.25f : 1.f);
                for (int j = 0; j < D; ++j) qh[j] = scale * axis[j] + 0.01f * nd(rng);
            } else if (c.kind == kEqual) {
                std::fill_n(qh, D, 1.f);
            } else if (c.kind == kCollision) {
                qh[0] = 1.f;
            } else if (learned) {
                qh[0] = 1.f + (float) (rng() % 16) / 128.f;
            } else {
                for (int j = 0; j < D; ++j) {
                    if (c.kind == kWide) qh[j] = coin(rng) == 0 ? 0.f : std::ldexp(nd(rng), expo(rng));
                    else if (c.kind == kSmall) qh[j] = (float) small(rng);
                    else qh[j] = nd(rng);
                }
            }
        }
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = c.ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    const int64_t last_nbid = steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)], active = last_nbid + 1;
    float *dp, *dd, *dq, *ref, *two;
    int32_t *dt, *ref_ids, *two_ids;
    void* scratch;
    const uint64_t sbytes = k::qsa_two_pass_scratch_bytes(nq_cap, max_blocks);
    const size_t n_sc = (size_t) (nq * max_blocks), n_id = (size_t) (nq * cap);
    ck(cudaMalloc(&dp, pooled.size() * 4)); ck(cudaMalloc(&dd, dead.size() * 4)); ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dt, steps.size() * 4)); ck(cudaMalloc(&ref, n_sc * 4)); ck(cudaMalloc(&two, n_sc * 4));
    ck(cudaMalloc(&ref_ids, n_id * 4)); ck(cudaMalloc(&two_ids, n_id * 4)); ck(cudaMalloc(&scratch, sbytes));
    ck(cudaMemcpy(dp, pooled.data(), pooled.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dd, dead.data(), dead.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dt, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice));

    // Leave the 3xTF32 reference contiguous.  For two-pass, put successive slot blocks in descending odd
    // physical slots with gaps.  A scorer ignoring the page table would read different keys.
    float* scattered = nullptr;
    int32_t* pages = nullptr;
    if (c.paged) {
        const int n = strata::core::SlotBlockTable::count(c.ctx);
        strata::core::SlotBlockPool pool(2 * n, {});
        strata::core::SlotBlockTable slots(pool, 0, c.ctx);
        for (int i = n; i > 0; --i) slots.ids.push_back(2 * i - 1);
        std::vector<int32_t> table(std::max<int64_t>(max_blocks, n * slots.pages));
        slots.fill_pages(table.data(), 0, n);
        std::vector<float> physical((size_t) (2 * n * slots.pages * D));
        for (int64_t b = 0; b < active; ++b)
            std::copy_n(pooled.data() + b * D, D, physical.data() + table[b] * D);
        ck(cudaMalloc(&scattered, physical.size() * sizeof(float)));
        ck(cudaMalloc(&pages, table.size() * sizeof(int32_t)));
        ck(cudaMemcpy(scattered, physical.data(), physical.size() * sizeof(float), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(pages, table.data(), table.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    const k::QsaKeys keys{c.paged ? scattered : dp, pages};
    auto finish = [&](bool ok) {
        if (c.paged) { ck(cudaFree(scattered)); ck(cudaFree(pages)); }
        ck(cudaFree(dp)); ck(cudaFree(dd)); ck(cudaFree(dq)); ck(cudaFree(dt)); ck(cudaFree(ref)); ck(cudaFree(two));
        ck(cudaFree(ref_ids)); ck(cudaFree(two_ids)); ck(cudaFree(scratch));
        return ok;
    };
    unsigned long long st0[tp::kStatCount];
    k::qsa_two_pass_stats(st0, true, nullptr);   // zero the counters
    // Exercise a conservative active bound on a short prefix in recycled scratch.
    const bool short_prefix = last_nbid < 1024 && max_blocks > 1024;
    if (short_prefix) ck(cudaMemset(scratch, 1, sbytes));
    const int64_t bound = short_prefix ? max_blocks : active;
    const bool geometry = tp::requested_from(std::getenv("STRATA_SELECT_GEOMETRY"));
    const bool reuse = geometry && c.kind == kCollision;
    const int calls = learned ? (int) (nq / kAuditRows + 2) : reuse ? 3 : 1;
    for (int batch = 0; batch < calls; ++batch) {
        // Let the audit visit every tile and wrap before moving the winners to previously cold pages.
        const bool shifted = learned && batch == calls - 1;
        // Reprepare after one 2048-row slice. Shift only the expected audit tile so
        // restarting the audit phase with the slice cannot pass this regression.
        const bool prepare = batch == 0 || (learned && batch == 8);
        const int64_t first = learned ? batch % (nq / kAuditRows) * kAuditRows : 0;
        if (shifted) for (int64_t h = first * H; h < (first + kAuditRows) * H; ++h) q[h * D + 1] = 2.f;
        // A first batch of zero vectors cannot reject any page. Reuse its prepared keys and
        // scratch for two batches with nonzero queries, both of which must still screen.
        const bool zero = reuse && batch == 0;
        if (zero) ck(cudaMemset(dq, 0, q.size() * 4));
        else ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemset(ref, 0x7f, n_sc * 4)); ck(cudaMemset(two, 0x3e, n_sc * 4));
        ck(cudaMemset(ref_ids, 0xff, n_id * 4)); ck(cudaMemset(two_ids, 0xee, n_id * 4));
        const int64_t rows = learned ? kAuditRows : nq;
        const int32_t* ref_steps = dt + first * k::kStepCount;
        if (!k::qsa_block_scores_tc(dp, dd, dq + first * H * D, ref_steps, rows, max_blocks, s, ref, nullptr, active)) {
            std::puts("SKIP: no tensor-core scorer on this card");
            std::exit(77);
        }
        k::qsa_block_topk(ref, ref_steps, rows, max_blocks, cap, s, ref_ids, nullptr, active);
        if ((prepare && !k::qsa_two_pass_keys(keys, last_nbid, nq_cap, max_blocks, scratch, sbytes, nullptr)) ||
            !k::qsa_block_scores_two_pass(keys, dd, dq, dt, nq, nq_cap, max_blocks, s, two, scratch, sbytes, nullptr, bound, two_ids, cap)) {
            std::fprintf(stderr, "FAIL: the two-pass scorer did not run (ctx %lld)\n", (long long) c.ctx);
            return finish(false);
        }
        if (learned) {
            if (!check_learned(batch, shifted, first, nq, cap, steps, ref_ids, two_ids)) return finish(false);
            continue;
        }
        k::qsa_two_pass_check(two, two_ids, ref, ref_ids, dt, nq, nq_cap, max_blocks, cap, scratch, nullptr);
        if (zero && (!k::qsa_two_pass_stats(st0, true, nullptr) || st0[tp::kGeoCalls] != 1 ||
                     st0[tp::kGeoEligible] != 64ull * nq || st0[tp::kGeoReject] || st0[tp::kGeoPages] ||
                     st0[tp::kChkQueries] != (unsigned long long) nq || st0[tp::kChkIdQueries] ||
                     st0[tp::kChkRescoredDiff] || st0[tp::kChkKeptOut] || st0[tp::kChkGeo])) {
            std::fprintf(stderr, "FAIL: first batch of zero vectors must match the reference and skip no pages\n");
            return finish(false);
        }
    }
    if (learned) return finish(true);
    ck(cudaDeviceSynchronize());
    unsigned long long st[tp::kStatCount];
    if (!k::qsa_two_pass_stats(st, true, nullptr)) { std::fprintf(stderr, "FAIL: counters\n"); return finish(false); }
    // the ids on the host too, every entry qsa_block_topk wrote
    std::vector<int32_t> a(n_id), b(n_id);
    ck(cudaMemcpy(a.data(), ref_ids, n_id * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(b.data(), two_ids, n_id * 4, cudaMemcpyDeviceToHost));
    int64_t bad_q = 0, compared = 0;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t n_kv = steps[(size_t) (i * k::kStepCount + k::kStepNKv)];
        const int64_t w = std::min<int64_t>(n_kv, steps[(size_t) (i * k::kStepCount + k::kStepWidth)]);
        compared += w;
        if (!std::equal(a.begin() + i * cap, a.begin() + i * cap + w, b.begin() + i * cap)) ++bad_q;
    }
    const bool compact = tp::requested_from(std::getenv("STRATA_SELECT_COMPACT")) && !std::getenv("STRATA_TOPK_OLD");
    bool geo_ok = st[tp::kChkGeoBad] == 0 && st[tp::kGeoReject] <= st[tp::kGeoEligible];
    if (short_prefix) geo_ok = geo_ok && st[tp::kGeoCalls] == 0;
    if (compact && !st[tp::kStFullTiles] && st[tp::kStQueries])
        geo_ok = geo_ok && st[tp::kFinalQueries] == st[tp::kStQueries] && st[tp::kFinalBlocks] > 0;
    if (!compact || c.kind == kEqual) geo_ok = geo_ok && !st[tp::kFinalQueries];
    if (!geometry || c.kind == kEqual)
        geo_ok = geo_ok && st[tp::kGeoPages] == 0 && st[tp::kChkGeo] == 0;
    if (geometry && clustered)  // A full re-score could hide a missed veto by overwriting the skipped scores.
        geo_ok = geo_ok && st[tp::kGeoPages] > 0 && st[tp::kGeoReject] > 0 && st[tp::kChkGeo] > 0 && st[tp::kStFullTiles] == 0;
    if (geometry && c.kind == kVeto)
        geo_ok = geo_ok && st[tp::kGeoReject] > st[tp::kChkGeo] / 31;
    const unsigned long long measured_calls = reuse ? calls - 1 : calls;  // first batch counted separately
    if (reuse) {
        // One 16-query tile per batch. The scorer preserves one anchor in each skipped page.
        const auto skipped = measured_calls * (64 - 17);
        geo_ok = geo_ok && st[tp::kGeoCalls] == measured_calls && st[tp::kGeoEligible] == measured_calls * nq * 64 &&
                 st[tp::kGeoReject] == skipped * nq && st[tp::kGeoPages] == skipped &&
                 st[tp::kChkGeo] == skipped * nq * (tp::kGeometryPageBlocks - 1) && !st[tp::kStFullTiles];
        std::printf("     after zero skips: screened %llu of %llu calls, %llu eligible query-page pairs, %llu rejected\n",
                    st[tp::kGeoCalls], measured_calls, st[tp::kGeoEligible], st[tp::kGeoReject]);
    }
    const bool ok = geo_ok && bad_q == 0 && st[tp::kChkIdQueries] == 0 &&
                    st[tp::kChkRescoredDiff] == 0 && st[tp::kChkKeptOut] == 0 &&
                    st[tp::kChkQueries] == measured_calls * nq;
    float ratio;
    const uint32_t rb = (uint32_t) st[tp::kChkRatioMax];
    std::memcpy(&ratio, &rb, 4);
    const unsigned long long kept = st[tp::kStQueries] - st[tp::kStFull];
    std::printf("%s ctx=%7lld stride=%5lld queries=%3lld %-20s%s: ids %lld queries differ (%lld ids compared); scored "
                "again %llu (%.1f per query), %llu of %llu scored-again blocks not bitwise; flagged %llu (%llu tiles in "
                "full); kept %llu, outside the bound %llu, max |S1-S3|/eps %.4f; skipped %llu page tiles, "
                "%llu skipped scores checked, %llu invalid\n",
                ok ? "ok  " : "FAIL", (long long) c.ctx, (long long) max_blocks, (long long) nq, kKindName[c.kind],
                c.paged ? " (paged)" : "", (long long) bad_q, (long long) compared, st[tp::kStBand], kept ? (double) st[tp::kStBand] / kept : 0.0,
                st[tp::kChkRescoredDiff], st[tp::kChkRescored], st[tp::kStFull], st[tp::kStFullTiles], st[tp::kChkKept],
                st[tp::kChkKeptOut], (double) ratio, st[tp::kGeoPages], st[tp::kChkGeo], st[tp::kChkGeoBad]);
    if (ok && benchmark) {
        // Repeat the same synthetic batch. Both paths read the slot table and run top-k. Charge one
        // preparation of the key norms for a short slice or eight full batches sharing the same keys.
        const int batches = nq == nq_cap ? 8 : 1;
        constexpr int repeats = 4, samples = 9;
        cudaEvent_t start, stop;
        ck(cudaEventCreate(&start)); ck(cudaEventCreate(&stop));
        auto trial = [&](bool fast) {
            ck(cudaEventRecord(start));
            for (int r = 0; r < repeats; ++r) {
                if (fast && !k::qsa_two_pass_keys(keys, last_nbid, nq_cap, max_blocks, scratch, sbytes, nullptr))
                    std::exit(1);
                for (int j = 0; j < batches; ++j) {
                    const bool scored = fast
                        ? k::qsa_block_scores_two_pass(keys, dd, dq, dt, nq, nq_cap, max_blocks, s, two, scratch,
                                                        sbytes, nullptr, active, two_ids, cap)
                        : k::qsa_block_scores_tc(keys, dd, dq, dt, nq, max_blocks, s, ref, nullptr, active);
                    if (!scored) std::exit(1);
                    if (!fast) k::qsa_block_topk(ref, dt, nq, max_blocks, cap, s, ref_ids, nullptr, active);
                }
            }
            ck(cudaEventRecord(stop));
            ck(cudaEventSynchronize(stop));
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, start, stop));
            return ms * 1000 / (repeats * batches);
        };
        trial(false);
        trial(true);
        float times[2][samples];
        for (int i = 0; i < samples; ++i) {
            const int first = i % 2;
            times[first][i] = trial(first);
            times[1 - first][i] = trial(1 - first);
        }
        for (auto& row : times) std::sort(row, row + samples);
        std::printf("paged ctx=%lld rows=%lld batches=%d median us/batch: 3xTF32 %.2f two-pass %.2f%s\n",
                    (long long) c.ctx, (long long) nq, batches, times[0][samples / 2], times[1][samples / 2],
                    clustered ? " (clustered pages)" : "");
        ck(cudaEventDestroy(start)); ck(cudaEventDestroy(stop));
    }
    if (ok && c.time && stride > 0) {   // one synthetic observation of each scorer (the bench worker measures the engine)
        cudaEvent_t e0, e1, e2;
        ck(cudaEventCreate(&e0)); ck(cudaEventCreate(&e1)); ck(cudaEventCreate(&e2));
        constexpr int N = 5;
        ck(cudaEventRecord(e0));
        for (int r = 0; r < N; ++r) k::qsa_block_scores_tc(dp, dd, dq, dt, nq, max_blocks, s, ref, nullptr, active);
        ck(cudaEventRecord(e1));
        for (int r = 0; r < N; ++r)
            k::qsa_block_scores_two_pass(keys, dd, dq, dt, nq, nq_cap, max_blocks, s, two, scratch, sbytes, nullptr, active);
        ck(cudaEventRecord(e2));
        ck(cudaEventSynchronize(e2));
        float t3 = 0, t2 = 0;
        ck(cudaEventElapsedTime(&t3, e0, e1)); ck(cudaEventElapsedTime(&t2, e1, e2));
        std::printf("     time per call (synthetic, one run): 3xTF32 scorer %.3f ms, two-pass %.3f ms (keys once per chunk "
                    "not included)\n", t3 / N, t2 / N);
        k::qsa_two_pass_stats(st, true, nullptr);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    }
    return finish(ok);
}
}  // namespace

int main(int argc, char** argv) {
    const bool benchmark = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    const bool learned = argc == 2 && std::strcmp(argv[1], "--learned") == 0;
    if (argc != 1 && !benchmark && !learned) {
        std::fprintf(stderr, "usage: qsa_two_pass_parity [--bench|--learned]\n");
        return 2;
    }
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    // AMD: the two-pass scorer is CUDA-only (qsa_select.cu builds stubs under HIP), so the engine keeps today's scorer
    std::puts("SKIP: the two-pass scorer is CUDA-only");
    return 77;
#endif
#if defined(_WIN32)
    if (std::getenv("STRATA_SELECT_TWO_PASS") == nullptr) _putenv_s("STRATA_SELECT_TWO_PASS", "1");
#else
    setenv("STRATA_SELECT_TWO_PASS", "1", 0);   // read once, at the first call
#endif
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::puts("SKIP: no CUDA device");
        return 77;
    }
    if (!k::qsa_two_pass_on()) {
        std::puts("FAIL: STRATA_SELECT_TWO_PASS is set to something other than 1");
        return 1;
    }
    if (learned) {
        if (!run({65536, 256, kLearned, false, true}, 65538)) return 1;
        std::puts("PASS: learned selection IDs valid, rotating audit tiles identical to 3xTF32, shift detected");
        return 0;
    }
    if (benchmark) {
        for (int ctx : {32768, 65536, 98304, 131072, 196608, 262144})
            for (int rows : {16, 64, 256})
                if (!run({ctx, rows, kIndexer, false, true}, 65538, true)) return 1;
        if (!run({262144, 256, kCluster, false, true}, 65538, true)) return 1;
        return 0;
    }
    const Case cases[] = {
        {2100, 64, kNormal, false},     {4096, 256, kNormal, false},   {9000, 37, kNormal, false},
        {20000, 256, kNormal, false},   {20481, 256, kSmall, false},   {32768, 256, kIndexer, false},
        {40000, 256, kWide, false},     {50000, 200, kNear, false},    {70000, 256, kDup, false},
        {131072, 256, kIndexer, false}, {131075, 129, kNormal, false}, {262144, 256, kIndexer, true},
        {262144, 256, kNormal, true},   {200003, 256, kSmall, false},  {65536, 256, kIndexer, true},
        // Cross a 128-cell slot boundary and end with a partial block and a partial query tile.
        {20615, 37, kIndexer, false, true}, {16519, 37, kTied, false, true},
        {98304, 256, kCluster, false}, {131083, 37, kVeto, false, true}, {131083, 37, kEqual, false, true},
        {8192 + 16, 16, kCollision, false},
    };
    bool all = true;
    for (const int64_t stride : {(int64_t) 0, (int64_t) 65538})
        for (const Case& c : cases) all = run(c, stride) && all;
    if (!all) {
        std::puts("FAIL: the two-pass selection differs from the 3xTF32 scorer's");
        return 1;
    }
    std::puts("PASS: two-pass ids identical to the 3xTF32 scorer's, scored-again blocks bitwise, kept blocks inside the bound");
    return 0;
}
