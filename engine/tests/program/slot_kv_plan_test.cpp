// CPU only. Each device in the fixture has a different mapping granularity.
#include "strata/program/slot_kv_plan.hpp"

#include "strata/core/kv_experts.hpp"
#include <random>
#include <cstdio>
#include <cstdlib>

namespace skv = strata::program::slot_kv;

static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", why); std::exit(1); }
}

int main() {
    check(skv::reserve(8000, 32000, 4, 262144) == 8004, "charge input and a single decode step");
    check(skv::target(8000, INT64_MAX, 262144) == 262144, "clamp before adding max_new");
    check(skv::reserve(8000, 2, 4, 262144) == 8002, "short final step");
    check(skv::reserve(262141, 4000, 4, 262144) == 262144, "no lookahead beyond context");

    // The third grant of a 98K read used to strand all seven running replies.
    const int growth = 7 * skv::decode_growth(98120, 92, 127, 1008, 4, 262144);
    check(growth == 56, "growth through renewable read");
    check(skv::decode_growth(4096, 92, 127, INT64_MAX, 4, 262144) == 1, "one piece");
    check(skv::decode_growth(4097, 92, 127, INT64_MAX, 4, 262144) == 2, "second piece");
    check(skv::decode_growth(98120, 92, 127, 32, 4, 262144) == 0, "short remaining reply");
    check(skv::decode_growth(98120, 92, 127, 33, 4, 262144) == 1, "last verifier row crosses a block");
    check(skv::decode_growth(98120, 92, 639, 1008, 4, 262144) == 4, "subtract backed cells");
    check(skv::decode_growth(98120, 262140, 262143, INT64_MAX, 4, 262144) == 1, "context boundary");
    check(skv::decode_growth(98120, 240, 255, 0, 4, 262144) == 0, "finished");

    struct Slot { bool active = false, read_held = false, partial = false; };
    std::vector<Slot> slots(5);
    slots[0].active = slots[1].read_held = slots[2].partial = slots[4].read_held = true;
    const std::vector<int64_t> want{100, 80, 40, 120, 96};
    std::vector<int64_t> mapped{40, 32, 16, 48, 80};
    auto reserved = [&](int64_t chunk, int resumed = -1) {
        return skv::reserved(slots, want, 4, resumed, [&](int b, int64_t cells) {
            return (cells + chunk - 1) / chunk - (mapped[b] + chunk - 1) / chunk;
        });
    };
    check(reserved(8) == 8 + 6 + 3 && reserved(16) == 4 + 3 + 2, "per-card rounding, idle and destination excluded");
    mapped[0] += 16;
    check(reserved(8) == 6 + 6 + 3, "growth consumes its own reservation");
    check(reserved(8, 2) == 6 + 6, "resumed partial transfers once");
    slots[0].active = slots[1].read_held = false;
    check(reserved(8) == 3, "finished and released group slots return unused reservations");
    slots[2].partial = false;
    check(reserved(8) == 0, "cancelled partial returns its reservation");
    using namespace strata::core;
    {
        SlotBlockPool card(128, {256});
        std::vector<uint8_t> plane(128 * 256);
        std::vector<SlotBlockTable> replies;
        for (int i = 0; i < 7; ++i) {
            replies.emplace_back(card, 0, 262144);
            check(replies.back().grow(92), "map running reply");
        }
        KvScratch read;
        const int loan = card.available() - growth;
        read.prepare(card, {{plane.data() + plane.size(), 256}}, loan);
        check(read.take(loan * 256) && !read.take(1), "leave room for decode");
        read.reserve();
        for (int p = 92; p < 1100; p += 4)
            for (auto& reply : replies) check(reply.grow(p + 4), "extend through borrowed workspace");
        check(card.available() == 0, "forecast covered last window");
        read.release();
        check(card.available() == loan, "return workspace only");
    }
    SlotBlockPool pool(99, {12,12,0,0,4});
    std::vector<SlotBlockTable> tables;
    for (int i=0; i<16; ++i) {
        tables.emplace_back(pool, 0, 4096);
        check(tables.back().grow(0), "pad row");
    }
    std::mt19937 random(128);
    for (int i=0; i<10000; ++i) {
        auto& a = tables[random()%16];
        auto& b = tables[random()%16];
        int len = random()%4097;
        const auto before = int(pool.free.size());
        SlotBlockPool::Reclaim claims;
        switch (i%4) {
            case 0: {
                int n = a.need(len, -1, claims);
                check(a.grow(len) == (n <= before), "admission equals capacity");
                check(before-int(pool.free.size()) == (n <= before ? n : 0), "failed growth is atomic");
                break;
            }
            case 1: {
                int n = a.excess(len, &claims);
                check(n == a.shrink(len), "shared reclamation counts final references only");
                break;
            }
            case 2: {
                int prefix = std::min<int64_t>(len, std::min(a.backed(), b.backed()));
                a.link(b, prefix);
                auto held = pool.free.size();
                a.link(b, prefix);
                check(pool.free.size()==held, "same hit twice");
                break;
            }
            case 3: {
                int n = a.need(a.backed(), len, claims);
                int first, copies = 0;
                if (n <= before) {
                    check(a.detach(len, [&](int,int) { ++copies; return true; }, first), "rewind");
                    check(copies <= 1 && n == before-int(pool.free.size()), "COW size and accounting");
                }
            }
        }
        std::vector<int> refs(99);
        int shared = 0;
        for (const auto& t : tables)
            for (int id : t.ids) shared += refs[id]++ != 0;
        check(pool.refs == refs && pool.shared == shared, "all physical owners agree");
        for (int id : pool.free) check(refs[id]++ == 0, "free list unique and disjoint");
        for (int n : refs) check(n, "no missing blocks");
    }
    std::puts("slot_kv_plan_test: 10000 allocator transitions OK");
}
