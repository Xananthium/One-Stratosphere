// CPU only. Compare the compact window indices against direct scans.
#include "strata/core/window_routes.hpp"
#include "strata/core/kv_experts.hpp"
#include "strata/core/replay_shape.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace strata::core;
constexpr int experts = 512;
int cases = 0;
void check(bool ok, const char* label) {
    if (!ok) {
        std::fprintf(stderr, "case %d failed: %s\n", cases, label);
        std::exit(1);
    }
}

void gpu_routes() {
    constexpr int first = 2, end = 5, cells = (end + 1) * experts;
    KvExperts kv;
    int32_t base[cells];
    std::fill_n(base, cells, -1);
    uint8_t weight = 0;
    kv.pointers.resize(cells);
    for (int i = first * experts; i < end * experts; ++i)
        if (i % 2) base[i] = i;
        else kv.pointers[i] = &weight;
    auto covered = [&] { return kv.covers(base, first * experts, end * experts); };
    check(covered(), "other stages do not affect this stage's coverage");
    base[first * experts + 1] = -1;
    check(!covered(), "a workspace loan disables the fully covered graph");
    base[first * experts + 1] = 7;
    kv.pointers[end * experts - 2] = nullptr;
    check(!covered(), "a KV recall disables the fully covered graph");
    kv.pointers[end * experts - 2] = &weight;
    check(covered(), "coverage recovers after both publications");

    int rows[] = {2, 2, 2, 4};
    for (bool indexed : {true, false}) {
        const auto mixed = replay_shape(rows, 4, false, indexed);
        const auto direct = replay_shape(rows, 4, true, indexed);
        check(mixed != direct, "separately captured variants keep their own forward graph");
        check((replay_shape(rows, 4, true, indexed, true) == mixed) == indexed,
              "only an indexed forward can share both expert modes");
        check(replay_commit_key(mixed, 8, true) == replay_commit_key(direct, 8, true),
              "both variants own the same save and verdict graphs");
        check(replay_commit_key(mixed, 8, true) != replay_commit_key(direct, 0, true),
              "pending verdicts have separate buffers");
        check(replay_commit_key(mixed, 8, false) != replay_commit_key(direct, 8, false),
              "legacy verdicts keep their variant");
    }
    std::vector<float> recent(cells, 0.125f);
    recent[first * experts] = 16777216.0f;   // adding 1 twice differs from adding 2
    std::vector<uint64_t> lifetime(cells, uint64_t(1) << 40);
    auto ref = recent;
    auto total = lifetime;
    std::vector<uint16_t> ids((end - first) * kMaxWindowEntries, UINT16_MAX);
    for (int width : {1, 4, 8, 9, 12, 16, 1}) {
        if (width > strata::kernels::kWindowMaxT) continue;
        ++cases;
        const int n = width * 10;
        for (int l = first; l < end; ++l)
            for (int i = 0; i < n; ++i) {
                // Include repeated experts, all draft rows and the final entry.
                int id = i < 3 ? 0 : i == n - 1 ? experts - 1 : (i * l) % 13;
                ids[(l - first) * n + i] = uint16_t(id);
                ++total[l * experts + id];
                ref[l * experts + id] += 1.0f;
            }
        check(fold_gpu_routes(ids.data(), first, end, n, experts, recent, lifetime), "tight route slab");
        check(recent == ref && lifetime == total, "exact route counts including later rejected proposals");
        ids[(end - first) * n - 1] = UINT16_MAX;
        check(!fold_gpu_routes(ids.data(), first, end, n, experts, recent, lifetime), "bad last entry fails");
        check(recent == ref && lifetime == total, "failed plans count no routes");
        for (auto& v : ref) v *= 0.73f;
        for (auto& v : recent) v *= 0.73f;
    }
}

void verify(int nt, int k, const int32_t* ids, const int32_t* kind) {
    ++cases;
    const int n = nt * k;
    std::vector<int16_t> index(experts, -1);
    const WindowRoutes routes(ids, nt, k, experts, index.data());
    check(std::all_of(index.begin(), index.end(), [](int i) { return i == -1; }), "GPU scratch reset");
    int32_t dst[kMaxWindowEntries], tok[kMaxWindowEntries];
    int groups = 0, entries = 0;
    for (int i = 0; i < n; ++i) {
        if (std::find(ids, ids + i, ids[i]) != ids + i) continue;
        const int q = groups++;
        check(q < routes.count && routes.first[q] == i, "first encounter order");
        int pos = entries, rank = k, rows = 0;
        routes.emit(i, dst, tok, entries);
        for (int j = i; j < n; ++j) {
            if (ids[j] != ids[i]) continue;
            check(pos < entries && dst[pos] == j && tok[pos] == j / k, "stable destination and token");
            ++pos;
            ++rows;
            rank = std::min(rank, j % k);
        }
        check(pos == entries && rows == routes.rows[q] && rank == routes.min_rank[q], "row count and minimum rank");
    }
    check(groups == routes.count && entries == n, "complete partition");

    const CpuWindowRoutes cpu(ids, kind, nt, k, experts, index.data());
    check(std::all_of(index.begin(), index.end(), [](int i) { return i == -1; }), "CPU scratch reset");
    std::vector<int32_t> misses;
    bool any = false;
    for (int t = 0; t < nt; ++t) {
        bool active = false;
        for (int i = t * k; i < (t + 1) * k; ++i) {
            if (kind[i] != -1) continue;
            any = active = true;
            if (ids[i] < 0 || ids[i] >= experts) continue;
            const auto q = std::find(misses.begin(), misses.end(), ids[i]) - misses.begin();
            if (q == (int) misses.size()) misses.push_back(ids[i]);
            check(q < cpu.count && cpu.miss_of[i] == q && cpu.miss[q] == ids[i] && cpu.job[q] == -1,
                  "CPU misses follow first unclaimed occurrence");
        }
        check(cpu.active[t] == active, "quantize only CPU rows");
    }
    check(cpu.any == any && cpu.count == (int) misses.size(), "CPU miss count");
}
}  // namespace

int main() {
    gpu_routes();
    std::mt19937 rng(127);
    for (int nt = 1; nt <= strata::kernels::kWindowMaxT; ++nt) {
        for (int k : {1, 8, 10, kMaxWindowEntries / nt}) {
            const int n = nt * k;
            std::vector<int32_t> ids(n), kind(n);
            for (int i = 0; i < n; ++i) ids[i] = experts - i - 1;
            verify(nt, k, ids.data(), kind.data());  // all resident
            std::fill(kind.begin(), kind.end(), -2);
            kind.back() = -1;
            verify(nt, k, ids.data(), kind.data());  // only the final row needs an activation
            std::fill(ids.begin(), ids.end(), 0);
            std::fill(kind.begin(), kind.end(), -1);
            verify(nt, k, ids.data(), kind.data());  // one expert, including windows wider than MAXT
            for (int r = 0; r < 32; ++r) {
                for (int i = 0; i < n; ++i) {
                    ids[i] = (int) (rng() % (r % 2 ? 13 : experts));
                    if (r % 4 == 0 && i % 7 == 0) ids[i] = i % 2 ? -1 : experts;
                    kind[i] = (int) (rng() % 5) - 2;  // includes partial helper claims and skipped tails
                }
                verify(nt, k, ids.data(), kind.data());
            }
        }
    }
    std::printf("window routes: %d cases passed\n", cases);
}
