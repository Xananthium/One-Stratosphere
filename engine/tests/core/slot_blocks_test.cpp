// A fragmented two-layer slot pool and a contiguous reference, on the same
// device. Exercise prefill, snapshots, fork, rewind and recycling end to end.
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/kv_experts.hpp"
#include "strata/core/layout.hpp"
#include "strata/core/vmm.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_select.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;
static std::string error;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s: %s\n", __LINE__, #x, error.c_str()); std::exit(1); } } while (0)
static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(1); }
}

// The workspace is larger than any single KV plane. Both surrounding
// intervals must stay byte-identical, including unaligned boundary pages.
static int scratch_loan() {
    if (!VmmSlab::granularity_on(0)) return 77;
    const ModelGeometry g;
    constexpr int blocks = 1031, layers = 4, context = 512, experts = 129;
    constexpr size_t bytes = 96u << 20;
    qsa_set_kv_q4(true);
    CHECK(qsa_slot_kv_pool_init(g, 0, layers, 1, context, blocks));
    const auto* layout = qsa_slot_kv_scratch(0);
    CHECK(layout->base);
    qsa_slot_kv_scope(true);
    QsaState st{};
    void* arena;
    ck(cudaMalloc(&arena, qsa_state_bytes(g, context, true)));
    CHECK(qsa_state_init(g, context, arena, st, nullptr, 0, QsaKvRole::Target, 0));
    auto& pool = st.blocks->pool;
    while (pool.available() > blocks - 197) pool.acquire();
    pool.lend(experts);
    auto planes = qsa_slot_kv_planes(0);
    for (const auto& p : planes) {
        CHECK(p.stride * blocks < bytes);
        ck(cudaMemset(p.end - p.stride * blocks, 1, p.stride * blocks));
    }
    KvScratch loan;
    loan.prepare(pool, planes, 810, layout);
    auto* ptr = loan.take(bytes);
    CHECK(ptr);
    loan.reserve();
    CHECK(pool.lent > experts && pool.lent <= 810);
    ck(cudaMemset(ptr, 2, bytes));
    size_t changed = 0;
    for (const auto& p : planes) {
        std::vector<uint8_t> host(p.stride * blocks);
        ck(cudaMemcpy(host.data(), p.end - host.size(), host.size(), cudaMemcpyDeviceToHost));
        const auto lo = host.end() - pool.lent * p.stride;
        const auto hi = host.end() - experts * p.stride;
        CHECK(std::all_of(host.begin(), lo, [](auto v){return v == 1;}));
        CHECK(std::all_of(hi, host.end(), [](auto v){return v == 1;}));
        changed += std::count(lo, hi, 2);
    }
    CHECK(changed == bytes);
    loan.release();
    CHECK(pool.lent == experts);
    qsa_state_release_host(st);
    ck(cudaFree(arena));
    std::puts("paged KV: shared scratch preserved live KV and expert bytes");
    return 0;
}

int main(int argc, char** argv) {
    if (cudaFree(nullptr) != cudaSuccess) return 77;
    if (argc == 2 && !std::strcmp(argv[1], "--scratch")) return scratch_loan();
    const ModelGeometry g;
    const auto s = qsa_shapes(g);
    constexpr int C = 512, B = C/4+2, L = 2, N = 3, Q = 32;
    cudaStream_t cs;
    ck(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
    qsa_set_kv_q4(true);
    CHECK(qsa_slot_kv_block_bytes(g, L) == L * 128 * 704);
    CHECK(qsa_slot_kv_pool_init(g, 0, L, N, C, N * SlotBlockTable::count(C)));
    QsaState slots[N+1][L];
    void* arenas[N+1][L];
    for (int b = 0; b <= N; ++b) {
        qsa_slot_kv_scope(b != N);
        for (int l = 0; l < L; ++l) {
            auto size = qsa_state_bytes(g, C, l == 0);
            ck(cudaMalloc(&arenas[b][l], size));
            auto n = qsa_state_init(g, C, arenas[b][l], slots[b][l], l ? slots[b] : nullptr,
                                    0, QsaKvRole::Target, l);
            CHECK(n && n <= size);
            qsa_state_zero(slots[b][l], g, cs);
        }
        if (b != N) CHECK(slots[b][0].blocks == slots[b][1].blocks &&
                          slots[b][0].page_table == slots[b][1].page_table);
    }
    ck(cudaStreamSynchronize(cs));
    auto& a = slots[0][0];
    auto& b = slots[1][0];
    auto& c = slots[2][0];
    CHECK(qsa_slot_kv_backed(a) == 127);
    for (int n = 128; n <= C; n += 128)
        for (int j = 0; j < N; ++j) CHECK(qsa_slot_kv_grow(slots[j][0], n));
    CHECK(qsa_slot_kv_pool_free(0) == 0);
    CHECK(!qsa_slot_kv_grow(a, C+1));
    std::mt19937 rng(781);
    std::vector<void*> allocs;
    auto upload = [&](const auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        T* p;
        ck(cudaMalloc((void**)&p, v.size()*sizeof(T)));
        ck(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
        allocs.push_back(p);
        return p;
    };
    auto values = [&](int n) {
        std::vector<float> v(n);
        for (auto& f : v) f = std::uniform_real_distribution<float>(-0.4f,0.4f)(rng);
        return upload(v);
    };
    auto* raw = values(C*128);
    auto* gamma = values(128);
    auto* k = values(C*512);
    auto* v = values(C*512);
    auto* q = values(Q*512);
    std::vector<int32_t> steps(Q*kStepCount);
    for (int i = 0; i < Q; ++i) qsa_step_fill(&steps[i*kStepCount], C-Q+i, s);
    auto* st = upload(steps);
    auto append = [&](QsaState& x) {
        QsaIndexerBuffers ib{x.idx_tail, x.idx_dead, x.idx_pooled, x.idx_block_pos, x.index_pages()};
        for (int i = 0; i < C; i += 127) {
            const int n = std::min(C-i, 127);
            native_qsa_indexer_append_batch(raw+i*128, n, i, 0, gamma, qsa_rms_eps(), ib, s, C, {}, cs);
            kv_append_q4(x.k_q4, x.v_q4, x.page_table, i, n, k+i*512, v+i*512, s, cs);
        }
    };
    for (int l = 0; l < L; ++l) {
        append(slots[0][l]);
        append(slots[N][l]);
    }
    auto scores = [&](const QsaState& x) {
        auto* out = upload(std::vector<float>(Q*B));
        if (!qsa_block_scores_tc(x.index_keys(), x.idx_dead, q, st, Q, B, s, out, cs, B))
            qsa_block_scores(x.index_keys(), x.idx_dead, q, st, Q, B, s, out, cs, B);
        std::vector<float> host(Q*B);
        ck(cudaStreamSynchronize(cs));
        ck(cudaMemcpy(host.data(), out, Q*B*4, cudaMemcpyDeviceToHost));
        return host;
    };
    auto left = scores(a), right = scores(slots[N][0]);
    CHECK(!std::memcmp(left.data(), right.data(), left.size()*4));

    uint64_t fingerprint = 0;
    ConversationKv saved;
    CHECK(conversation_kv_save(saved, slots[N][0], g, C, true, error));
    CHECK(conversation_kv_verify(saved, a, g, C, true, fingerprint, error));
    CHECK(conversation_kv_verify(saved, slots[0][1], g, C, true, fingerprint, error));
    for (int l = 0; l < L; ++l) CHECK(conversation_kv_copy(slots[0][l], slots[1][l], g, C, true, error));
    CHECK(qsa_slot_kv_shared(0) == C/128 && qsa_slot_kv_pool_free(0) == C/128);
    CHECK(conversation_kv_verify(saved, b, g, C, true, fingerprint, error));
    CHECK(conversation_kv_verify(saved, slots[1][1], g, C, true, fingerprint, error));
    CHECK(b.blocks->shrink(259) == 1);
    CHECK(qsa_slot_kv_private(b, 259));
    CHECK(qsa_slot_kv_shared(0) == 2 && b.blocks->ids[2] != a.blocks->ids[2]);
    ConversationKv prefix;
    CHECK(conversation_kv_save(prefix, slots[N][0], g, 259, true, error));
    CHECK(conversation_kv_verify(prefix, b, g, 259, true, fingerprint, error));
    CHECK(!conversation_kv_save(prefix, b, g, 384, true, error));
    error.clear();
    CHECK(conversation_kv_restore_prefix(saved, c, g, C, 259, true, error));
    CHECK(conversation_kv_verify(prefix, c, g, 259, true, fingerprint, error));
    CHECK(conversation_kv_restore(saved, c, g, C, true, error));
    CHECK(conversation_kv_verify(saved, c, g, C, true, fingerprint, error));
    ConversationCapture how;
    how.own_copies = true;
    size_t reused = 0;
    CHECK(conversation_kv_save(prefix, c, g, C, true, error, 259, &reused, how));
    CHECK(reused == 256*704);
    CHECK(conversation_kv_verify(prefix, slots[N][0], g, C, true, fingerprint, error));
    // An odd slice crosses physical pages and splits a packed KV row.
    // The pooled index includes its mutable spare at the exact boundary.
    {
        ConversationCapture staged = how;
        staged.staging_bytes = 65535;
        for (auto& p : staged.staging) ck(cudaHostAlloc(&p, staged.staging_bytes, cudaHostAllocPortable));
        ConversationKv partial;
        CHECK(conversation_kv_save(partial, b, g, 259, true, error, 0, nullptr, staged));
        CHECK(conversation_kv_verify(partial, b, g, 259, true, fingerprint, error));
        size_t shared = 0;
        CHECK(conversation_kv_save(partial, c, g, C, true, error, 259, &shared, staged));
        CHECK(shared == 256*704);
        CHECK(conversation_kv_verify(partial, slots[N][0], g, C, true, fingerprint, error));
        for (auto p : staged.staging) ck(cudaFreeHost(p));
    }
    // Saved prefixes stay on GPU. Poison the RAM copies below the
    // resident boundary so a redundant transfer would fail the byte check.
    ConversationKv donor = saved;
    for (auto* plane : {&donor.k, &donor.v, &donor.pooled}) {
        CHECK(plane->visit(0, 32, [](uint8_t* p, size_t n, size_t) {
            std::memset(p, 0xab, n);
            return true;
        }));
    }
    CHECK(conversation_kv_restore_prefix(donor, c, g, C, C, true, error, 256));
    CHECK(conversation_kv_verify(saved, c, g, C, true, fingerprint, error));
    CHECK(!conversation_kv_restore_prefix(donor, c, g, C, C, true, error, 257));
    error.clear();
    ConversationKv forked = saved;
    size_t peak = 0;
    CHECK(conversation_kv_capture_bytes(forked, b, g, 259, true, peak, error, 256));
    reused = 0;
    CHECK(conversation_kv_save(forked, b, g, 259, true, error, 256, &reused, how));
    CHECK(reused == 256*704 && forked.bytes() <= peak);
    CHECK(conversation_kv_verify(forked, b, g, 259, true, fingerprint, error));
    CHECK(conversation_kv_verify(saved, a, g, C, true, fingerprint, error));
    SessionKvSource source;
    CHECK(conversation_kv_source(source, c, g, C, true, error));
    std::vector<uint8_t> stream(source.sizes[0]), ref(stream.size());
    CHECK(source.read(0, 31, stream.data()+31, stream.size()-31));
    ck(cudaMemcpy(ref.data(), slots[N][0].k_q4, ref.size(), cudaMemcpyDeviceToHost));
    CHECK(!std::memcmp(stream.data()+31, ref.data()+31, ref.size()-31));

    // Clear and reuse a sibling. Neither reset nor detached writes can
    // erase the donor's data, including the final spare at max context.
    CHECK(qsa_slot_kv_private(b, 0));
    CHECK(qsa_slot_kv_shared(0) == 0);
    qsa_state_zero(b, g, cs);
    CHECK(qsa_slot_kv_grow(b, C));
    append(b);
    ck(cudaStreamSynchronize(cs));
    CHECK(conversation_kv_verify(saved, a, g, C, true, fingerprint, error));
    CHECK(conversation_kv_verify(saved, b, g, C, true, fingerprint, error));
    for (auto* p : allocs) ck(cudaFree(p));
    for (int i = 0; i <= N; ++i) for (int l = 0; l < L; ++l) {
        qsa_state_release_host(slots[i][l]);
        ck(cudaFree(arenas[i][l]));
    }
    ck(cudaStreamDestroy(cs));
    std::puts("paged KV: fragmented prefill, fork, rewind, restore, transfer, recycle bitwise OK");
}
