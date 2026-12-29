#include "strata/core/conversation_memory.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <sstream>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

using namespace strata::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

// #5697: evict_for_ram over a fake machine.  Four parked conversations of `entry` bytes; an eviction gives back `ratio` of
// its bytes to the reading (0: the C library keeps it).  The park needs `need` bytes above `floor`.
struct FakeRam {
    uint64_t avail;
    std::vector<size_t> parked;
    double ratio;
    std::optional<uint64_t> last;
    bool admit(uint64_t need, uint64_t floor) { last = avail; return conversation_memory_admit(last, need, floor); }
    size_t evict() {
        if (parked.empty()) return 0;
        const size_t b = parked.front();
        parked.erase(parked.begin());
        avail += (uint64_t) (b * ratio);
        return b;
    }
};
void evict_for_ram_cases() {
    constexpr uint64_t MiB = uint64_t(1) << 20, GiB = MiB << 10;
    const uint64_t floor = 2 * GiB, need = 3 * GiB;
    auto run = [&](FakeRam& m, size_t max) {
        return evict_for_ram([&] { return m.admit(need, floor); }, [&] { return m.last; }, [&] { return m.evict(); }, max);
    };
    {   // the memory comes back: evict until it fits, no further
        FakeRam m{4 * GiB, {GiB, GiB, GiB, GiB}, 1.0, {}};
        const EvictForRam r = run(m, 4);
        check(r.fits && r.evicted == 1 && !r.no_progress && m.parked.size() == 3, "memory that comes back: one eviction, it fits");
    }
    {   // #5697: the memory stays in the heap: one eviction shows nothing, the gate stops, three stay parked
        FakeRam m{4 * GiB, {GiB, GiB, GiB, GiB}, 0.0, {}};
        const EvictForRam r = run(m, 4);
        check(!r.fits && r.evicted == 1 && r.no_progress && m.parked.size() == 3,
              "memory that does not come back: one eviction, then the gate stops; three stay parked");
        // the loop it replaces (generate.cpp before #5697's fix) went on to the slot bound and emptied the cache
        FakeRam old{4 * GiB, {GiB, GiB, GiB, GiB}, 0.0, {}};
        bool fits = old.admit(need, floor);
        size_t evicted = 0;
        while (!fits && evicted < 4 && old.evict() > 0) { ++evicted; fits = old.admit(need, floor); }
        check(!fits && evicted == 4 && old.parked.empty(), "(the old loop: four evictions, an empty cache, refused anyway)");
    }
    {   // half comes back: progress, it goes on until it fits
        FakeRam m{4 * GiB, {GiB, GiB, GiB, GiB}, 0.6, {}};
        const EvictForRam r = run(m, 4);
        check(r.fits && r.evicted == 2 && m.parked.size() == 2, "most of it comes back: two evictions, it fits");
    }
    {   // already fits: nothing is evicted
        FakeRam m{8 * GiB, {GiB, GiB}, 0.0, {}};
        const EvictForRam r = run(m, 4);
        check(r.fits && r.evicted == 0 && m.parked.size() == 2, "a park that fits evicts nothing");
    }
    {   // small entries: a gain of 64 MiB or more counts as progress even under half (the reading moves in coarse steps)
        FakeRam m{4 * GiB + 700 * MiB, {200 * MiB, 200 * MiB, 200 * MiB, 200 * MiB}, 0.4, {}};
        const EvictForRam r = run(m, 4);
        check(r.evicted == 4 && !r.no_progress && !r.fits, "80 MiB back per 200 MiB entry is progress: all four go, still short");
    }
    {   // the slot bound and an empty cache end the loop as before
        FakeRam m{3 * GiB, {GiB, GiB}, 1.0, {}};
        const EvictForRam r = run(m, 1);
        check(!r.fits && r.evicted == 1 && m.parked.size() == 1, "max_evictions bounds the loop");
        FakeRam e{4 * GiB, {}, 1.0, {}};
        check(!run(e, 4).fits && e.parked.empty(), "nothing parked: refused, nothing to evict");
    }
    {   // #2253: short by more than every parked conversation holds: nothing is evicted, the four stay parked
        auto run2253 = [&](FakeRam& m) {
            return evict_for_ram([&] { return m.admit(need, floor); }, [&] { return m.last; }, [&] { return m.evict(); }, 4,
                                 need + floor, (uint64_t) 4 * GiB);
        };
        FakeRam m{512 * MiB, {GiB, GiB, GiB, GiB}, 1.0, {}};   // short by 4.5 GiB, 4 GiB parked
        const EvictForRam r = run2253(m);
        check(!r.fits && r.evicted == 0 && r.cannot_help && r.short_by == need + floor - 512 * MiB && m.parked.size() == 4,
              "#2253: a shortfall beyond what is parked evicts nothing");
        // the same machine through the loop without the check (base): all four go, refused anyway
        FakeRam old{512 * MiB, {GiB, GiB, GiB, GiB}, 1.0, {}};
        const EvictForRam o = run(old, 4);
        check(!o.fits && o.evicted == 4 && old.parked.empty() && !o.cannot_help, "(without the check: four evictions, an empty cache, refused)");
        // short by exactly what is parked: the evictions can make it, so they run
        FakeRam e{1 * GiB, {GiB, GiB, GiB, GiB}, 1.0, {}};
        const EvictForRam x = run2253(e);
        check(x.fits && x.evicted == 4 && !x.cannot_help, "#2253: short by exactly what is parked: all four go and it fits");
        // already fits: the check never runs
        FakeRam f{8 * GiB, {GiB}, 0.0, {}};
        check(run2253(f).fits && f.parked.size() == 1, "#2253: a park that fits evicts nothing and is not refused");
        // an unknown reading: no figure to compare, the old rule (evict, refuse) stands
        FakeRam u{512 * MiB, {GiB}, 1.0, {}};
        const EvictForRam ur = evict_for_ram([&] { u.last.reset(); return false; }, [&] { return u.last; }, [&] { return u.evict(); }, 4,
                                             need + floor, (uint64_t) 1 * GiB);
        check(!ur.cannot_help && ur.evicted == 1, "#2253: an unknown reading is not taken for a shortfall");
    }
    {   // an unknown reading never fits and never counts as no-progress
        FakeRam m{4 * GiB, {GiB}, 1.0, {}};
        const EvictForRam r = evict_for_ram([&] { m.last.reset(); return false; }, [&] { return m.last; }, [&] { return m.evict(); }, 4);
        check(!r.fits && r.evicted == 1 && !r.no_progress, "an unknown reading: refused (the old rule), not taken for no progress");
    }
}
}

int main() {
    evict_for_ram_cases();
    for (const char* text : {"", "MemFree: 100 kB\n", "MemAvailable: -1 kB\n",
                            "MemAvailable: +1 kB\n", "MemAvailable: 1 MB\n",
                            "MemAvailable: 1\n", "MemAvailable: 1x kB\n",
                            "MemAvailable: 18446744073709551615 kB\n",
                            "MemAvailable: 18446744073709551616 kB\n",
                            "MemAvailable: 1 kB trailing\n",
                            "MemAvailable: 1 kB\nMemAvailable: 2 kB\n"}) {
        std::istringstream input(text);
        check(!conversation_mem_available(input), "missing/malformed telemetry is unknown");
    }
    std::istringstream normal("MemTotal: 999999 kB\nMemAvailable:    12345 kB\nSwapFree: 777 kB\n");
    check(conversation_mem_available(normal) == 12345ULL * 1024, "only MemAvailable is counted");
    std::istringstream zero("MemAvailable: 0 kB");
    check(conversation_mem_available(zero) == 0, "zero available memory is known");
    std::istringstream broken("MemAvailable: 123 kB\n");
    broken.setstate(std::ios::badbit);
    check(!conversation_mem_available(broken), "I/O failure declines admission");
    check(!conversation_memory_admit({}, 0, 0), "unknown fails closed even with zero floor");
    check(conversation_memory_admit(100, 40, 60), "exact allocation plus floor fits");
    check(!conversation_memory_admit(99, 40, 60), "one byte below required memory rejected");
    check(!conversation_memory_admit(59, 0, 60), "floor subtraction cannot underflow");
    check(conversation_memory_admit(60, 0, 60), "post-capture floor check");
    check(!conversation_memory_admit(100, std::numeric_limits<uint64_t>::max(), 1), "allocation arithmetic cannot overflow");
    check(conversation_memory_admit(std::numeric_limits<uint64_t>::max(),
                                   std::numeric_limits<uint64_t>::max(), 0), "maximal exact bound");
    check(!conversation_memory_admit(std::numeric_limits<uint64_t>::max(),
                                    std::numeric_limits<uint64_t>::max(), 1), "maximal sum overflow rejected");
    // #3493: the budget used when --conversation-cache-mib is not given
    const auto GiB = [](uint64_t n) { return n << 30; };
    check(auto_conversation_cache_mib({}, 2560) == 0, "unknown telemetry: no cache");
    check(auto_conversation_cache_mib(GiB(2), 2560) == 0, "below the parking floor: off");
    check(auto_conversation_cache_mib(GiB(4), 2560) == 0, "4 GiB free: 40% of 1.5 GiB is under 1 GiB: off");
    check(auto_conversation_cache_mib(GiB(8), 2560) == 2048, "8 GiB free: 40% of 5.5 GiB, in steps of 256");
    check(auto_conversation_cache_mib(GiB(20), 2560) == 7168, "20 GiB free: 40% of 17.5 GiB");
    check(auto_conversation_cache_mib(GiB(40), 2560) == 8192, "capped at 8 GiB");
    check(auto_conversation_cache_mib(GiB(1000), 0) == 8192, "a big server: still the cap");
    check(auto_conversation_cache_mib(GiB(40), 1000000) == 0, "a floor above the RAM: off, no underflow");
    // ---- STRATA_GATE_EVICT: gate_evict_to_fit's stop rule against a fake cache and a fake reading
    check(gate_evict_returned(100, 150, 100), "an eviction that raised the reading by half its size returned");
    check(!gate_evict_returned(100, 149, 100), "one byte under half its size: not returned");
    check(!gate_evict_returned(100, 90, 0), "a falling reading is not returned, even for an empty entry");
    check(gate_evict_returned(100, 100, 1), "half of one byte rounds down: an unchanged reading counts");
    check(!gate_evict_returned({}, 200, 10) && !gate_evict_returned(100, {}, 10), "unknown on either side: not returned");
    check(gate_evict_can_help(50, 60, 40, 70), "all evictable back would just cover it");
    check(!gate_evict_can_help(50, 59, 40, 70), "one byte short even with everything back");
    check(!gate_evict_can_help({}, 1000, 0, 0), "unknown reading: evicting cannot be shown to help");
    check(gate_evict_can_help(std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(), 1, 1),
          "available plus evictable saturates instead of wrapping");
    struct Fake {
        std::vector<uint64_t> entries;   // accounted bytes, oldest first
        std::vector<uint64_t> returns;   // what the k-th eviction gives back to the reading (default: all of it)
        std::optional<uint64_t> avail;
        size_t samples = 0, evicted = 0;
        uint64_t evictable() const { uint64_t n = 0; for (uint64_t e : entries) n += e; return n; }
        GateEvictOutcome run(uint64_t allocation, uint64_t floor, size_t max_evictions) {
            return gate_evict_to_fit(
                [&]() -> std::optional<uint64_t> { ++samples; return avail; },
                [&]() -> std::optional<uint64_t> {
                    return entries.empty() ? std::nullopt : std::optional<uint64_t>(entries.front());
                },
                [&] {
                    if (entries.empty()) return false;
                    const uint64_t back = evicted < returns.size() ? returns[evicted] : entries.front();
                    if (avail) *avail += back;
                    entries.erase(entries.begin());
                    ++evicted;
                    return true;
                },
                evictable(), allocation, floor, max_evictions);
        }
    };
    {   // it fits already: one reading, nothing evicted
        Fake f{{100, 100}, {}, 500};
        const auto r = f.run(100, 100, 8);
        check(r.admitted && r.evicted == 0 && f.samples == 1 && f.entries.size() == 2, "fits: nothing evicted");
    }
    {   // every eviction returns its memory: oldest first, stop as soon as it fits
        Fake f{{100, 100, 100, 100}, {}, 0};
        const auto r = f.run(150, 0, 8);
        check(r.admitted && r.evicted == 2 && r.freed == 200 && r.rose() == 200 && f.entries.size() == 2,
              "returning evictions: just enough of them, oldest first");
    }
    {   // malloc keeps everything (#3115): two evictions in a row gave nothing back - stop, the rest stays parked
        Fake f{{100, 100, 100, 100, 100}, {0, 0, 0, 0, 0}, 0};
        const auto r = f.run(150, 0, 8);
        check(!r.admitted && r.stalled && !r.hopeless && r.evicted == 2 && f.entries.size() == 3 && r.rose() == 0,
              "two non-returning evictions in a row stop the loop; the cache is not emptied for nothing");
    }
    {   // a returning eviction resets the count: stall, return, stall, stall -> stops after four
        Fake f{{100, 100, 100, 100, 100, 100}, {0, 100, 0, 0}, 0};
        const auto r = f.run(1000, 0, 8);
        check(r.evicted == 0 && r.hopeless, "600 evictable cannot cover 1000: nothing is evicted at all");
        Fake g{{100, 100, 100, 100, 100, 100}, {0, 100, 0, 0}, 0};
        const auto s = g.run(350, 0, 8);
        check(!s.admitted && s.stalled && s.evicted == 4 && s.rose() == 100 && g.entries.size() == 2,
              "the stall count is consecutive: a returning eviction in between resets it");
    }
    {   // half-returned is returned: 60 of 100 back each time, keeps going until it fits
        Fake f{{100, 100, 100, 100}, {60, 60, 60, 60}, 0};
        const auto r = f.run(150, 0, 8);
        check(r.admitted && r.evicted == 3 && r.rose() == 180, "evictions returning more than half their size go on");
    }
    {   // the rest can no longer cover it: stop early (hopeless), here after the first half-return
        Fake f{{100, 100, 100}, {50, 0, 0}, 0};
        const auto r = f.run(300, 0, 8);
        check(!r.admitted && r.hopeless && !r.stalled && r.evicted == 1 && f.entries.size() == 2,
              "after a partial return the rest (200) cannot lift 50 to 300: stop");
    }
    {   // the floor counts as part of the need; the slot bound caps the loop
        Fake f{{100, 100, 100, 100}, {}, 0};
        const auto r = f.run(100, 200, 2);
        check(!r.admitted && r.evicted == 2 && !r.stalled && !r.hopeless, "max_evictions bounds the loop");
        Fake g{{100, 100, 100, 100}, {}, 0};
        check(g.run(100, 200, 8).evicted == 3, "allocation plus floor: three of 100 for 100 + 200");
    }
    {   // unknown reading: no eviction (the old loop emptied the cache against it and refused anyway)
        Fake f{{100, 100}, {}, std::nullopt};
        const auto r = f.run(0, 0, 8);
        check(!r.admitted && r.hopeless && r.evicted == 0 && f.entries.size() == 2, "unknown reading: nothing evicted");
    }
    {   // nothing evictable (empty, or only pinned entries: evictable 0) and short: hopeless at once
        Fake f{{}, {}, 10};
        const auto r = f.run(100, 0, 8);
        check(!r.admitted && r.hopeless && r.evicted == 0 && f.samples == 1, "empty cache: one reading, no loop");
    }
    {   // a fit reached on the stalling eviction still admits (the stop rule only applies while it does not fit)
        Fake f{{100, 100, 100}, {0, 40}, 60};
        const auto r = f.run(100, 0, 8);
        check(r.admitted && !r.stalled && r.evicted == 2 && f.entries.size() == 1,
              "the second short return still lifts it to the need: admitted, not stalled");
    }
    // Test the real provider without assuming any particular amount of free RAM.
    const auto available = available_host_bytes();
    check(!available || conversation_memory_admit(available, 0, 0), "provider returns bytes or unknown");
#if defined(_WIN32)
    // Unknown must fail closed in production, but must not let a broken Windows provider pass this test.
    // Compare with total physical memory, not a second available reading: other processes can allocate
    // between calls. No pressure allocation or fixed free-memory assumption is needed.
    MEMORYSTATUSEX physical{};
    physical.dwLength = sizeof physical;
    check(GlobalMemoryStatusEx(&physical) != 0, "Windows physical-memory API is available");
    check(available.has_value() && *available <= physical.ullTotalPhys,
          "Windows provider returns a known, physically bounded sample");
#endif
    std::printf("conversation_memory_test: %d checks passed\n", checks);
}
