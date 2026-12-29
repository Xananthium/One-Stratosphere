#include "strata/program/prefill_step.hpp"
#include "strata/program/ready_batch.hpp"
#include "strata/program/slot_kv_plan.hpp"
#include "strata/prefill/pieces.hpp"
#include "strata/core/replay_shape.hpp"
#include "strata/kernels/indexed_gdn.hpp"
#include <chrono>
#include <cstdio>
#include <deque>
#include <future>
#include <random>
#include <set>
#include <stdexcept>

using strata::program::prefill_step;
using Counts = std::vector<int64_t>;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

static int reader_retirement() {
    using strata::prefill::Completion;
    // Stage order is independent of the handoff order. A failed final
    // copy or a truncated plan never contributes an acknowledgement.
    for (int failed : {-1, 0, 1, 2}) {
        int writes[3]{}, observed = 0, calls = 0;
        Completion done{3, [&] {
            observed = writes[0] + writes[1] + writes[2];
            ++calls;
        }};
        std::future<void> stages[3];
        for (int i = 0; i < 3; ++i)
            stages[i] = std::async(std::launch::async, [&, i] {
                writes[i] = 1 << i;
                if (i != failed) done.arrive();
            });
        for (auto& f : stages) f.get();
        CHECK(calls == (failed < 0));
        CHECK(observed == (failed < 0 ? 7 : 0));
    }
    using strata::program::continue_prefill;
    CHECK(continue_prefill(7 * 8192, 3, 2816, 11008));
    CHECK(continue_prefill(3 * 16384, 3, 4608, 11008));
    CHECK(!continue_prefill(98120, 3, 256, 11008));
    CHECK(!continue_prefill(100, 3, 0, 11008));
    // A completed leader and seven queued peers. Four can enter decode
    // before the final grant, which prices all five live verifier windows.
    Counts left(8, 8192);
    left[0] = 0;
    const auto first = prefill_step(left, 33024, 4);
    CHECK(first[0] == 0 && std::count(first.begin(), first.end(), 8192) == 4);
    for (size_t i = 0; i < left.size(); ++i) left[i] -= first[i];
    CHECK(prefill_step(left, 33024, 5 * 4) == left);
    return 0;
}

static int rolling_feed() {
    using namespace strata::prefill;
    using namespace std::chrono_literals;
    std::string err;
    const std::string failure = "last stage failed";
    {
        // Three 5504-row pieces remain at the ninth handoff of a long
        // read. Accept two short arrivals while the issued IDs are borrowed.
        std::deque<int> pieces{1,2,3,4,5,6,7,8,9,10,11,12};
        const auto* held = &pieces[8];
        pieces.push_back(13);
        const auto resume = serve_next(pieces, 9, 12, 0);
        CHECK(pieces[9] == 13 && pieces[10] == 10);
        pieces.push_back(14);
        serve_next(pieces, 10, 13, resume);
        CHECK(held == &pieces[8] && *held == 9);
        CHECK(pieces == std::deque<int>({1,2,3,4,5,6,7,8,9,13,10,14,11,12}));
    }
    {
        struct Slice { int reader, n; };
        std::deque<std::vector<Slice>> pieces{
            {{0,7630}}, {{0,6}}, {{1,2066},{2,2102},{3,1686}}, {{1,2066},{2,2100},{3,1684}}
        };
        const auto* held = pieces[0].data();
        CHECK(!share_handoff(pieces, 1, 5859) && pieces.size() == 4);
        CHECK(share_handoff(pieces, 1, 7680) == 5860 && pieces.size() == 3);
        CHECK(pieces[0].data() == held && held->n == 7630);
        CHECK(pieces[1].size() == 4 && pieces[1][0].n == 6 && pieces[1][3].reader == 3);
        CHECK(pieces[2].size() == 3 && pieces[2][1].n == 2100);
    }
    {
        // The handoff is occupied. Start the next piece before collecting
        // the previous result, even when the scheduler replaced the suffix.
        std::deque<int> pieces{1, 2, 3};
        Counts launched, offers;
        std::promise<bool> done;
        std::future<bool> worker;
        Handoff chain[] = {{worker, failure}};
        auto launch = [&](size_t i) {
            launched.push_back(pieces[i]);
            if (i) {
                done.set_value(true);
                if (!worker.valid() || !worker.get()) return false;
                done = std::promise<bool>();
            }
            worker = done.get_future();
            return true;
        };
        const auto issued = run_pieces(pieces, launch, [&](size_t sent) {
            offers.push_back(sent);
            if (sent == 1) {
                pieces.resize(sent);
                pieces.push_back(4);
                pieces.push_back(5);
            }
            return false;
        }, [&](bool closing) {
            if (launched.size() != 3) return Tail::failed;
            done.set_value(true);
            return wait_tail(chain, closing, err);
        });
        CHECK(issued == 3 && launched == Counts({1,4,5}) && offers == Counts({1,2,3}));
        CHECK(!worker.valid());
    }
    {
        // Only the first worker may install the last worker's future. The
        // last worker cannot finish until a late arrival actually launches.
        std::deque<int> pieces{7};
        std::promise<void> arrived;
        std::future<bool> last, first;
        Handoff chain[] = {{first, failure}, {last, failure}};
        auto launch = [&](size_t i) {
            if (!i) {
                first = std::async(std::launch::async, [&, id = &pieces[i]] {
                    last = std::async(std::launch::async, [&, id] {
                        return arrived.get_future().wait_for(5s) == std::future_status::ready && *id == 7;
                    });
                    return true;
                });
                return true;
            }
            const bool live = !first.valid() && last.valid() && last.wait_for(0ms) == std::future_status::timeout;
            arrived.set_value();
            return live && pieces[i] == 8;
        };
        const auto issued = run_pieces(pieces, launch, [&](size_t sent) {
            if (sent == 1 && !first.valid()) pieces.push_back(8);
            return false;
        }, [&](bool closing) { return wait_tail(chain, closing, err); });
        CHECK(issued == 2 && !first.valid() && !last.valid() && err.empty());
    }
    for (bool ok : {true, false}) {
        // No new work. Poll the same prefix until the final stage settles.
        std::deque<int> pieces{1};
        std::promise<bool> done;
        auto worker = done.get_future();
        Handoff chain[] = {{worker, failure}};
        Counts offers;
        const auto issued = run_pieces(pieces, [](size_t) { return true; }, [&](size_t sent) {
            offers.push_back(sent);
            if (offers.size() == 3) done.set_value(ok);
            return false;
        }, [&](bool closing) { return wait_tail(chain, closing, err); });
        CHECK(offers == Counts({1,1,1}) && !worker.valid());
        CHECK(issued == (ok ? 1u : 0u) && (ok ? err.empty() : err == failure));
    }
    {
        std::deque<int> pieces{1, 2, 3};
        int launches = 0, drains = 0;
        auto launch = [&](size_t) { return ++launches != 2; };
        auto drain = [&](bool closing) { ++drains; return closing ? Tail::drained : Tail::failed; };
        CHECK(run_pieces(pieces, launch, [](size_t n) { return n == 1; }, drain) == 1);
        CHECK(launches == 1 && drains == 1);
        launches = 0;
        CHECK(run_pieces(pieces, launch, [](size_t) { return false; }, drain) == 0);
        CHECK(launches == 2 && drains == 1);
        size_t committed = 0;
        try {
            committed = run_pieces(pieces, launch, [](size_t) -> bool { throw std::runtime_error("cancel"); }, drain);
            CHECK(false);
        } catch (const std::runtime_error&) {}
        CHECK(committed == 0 && launches == 3 && drains == 1);
    }
    return 0;
}

static int check_plan(std::vector<strata::program::PrefillRange> ranges, int stages, int64_t capacity,
                      const std::vector<Counts>& expected = {}) {
    std::vector<Counts> plan;
    Counts cursor;
    for (const auto& r : ranges) cursor.push_back(r.pos);
    bool valid = true;
    const auto peak = strata::program::prefill_pieces(ranges, stages, capacity,
        [&](size_t piece, size_t slot, int64_t pos, int64_t n) {
            if (piece == plan.size()) plan.emplace_back(ranges.size(), 0);
            valid &= n > 0 && pos == cursor[slot] && plan.at(piece)[slot] == 0;
            plan[piece][slot] = n;
            cursor[slot] += n;
        });
    CHECK(valid && (expected.empty() || plan == expected));
    int64_t largest = 0;
    for (const auto& piece : plan) {
        const int64_t rows = std::accumulate(piece.begin(), piece.end(), int64_t{0});
        CHECK(rows > 0 && rows <= capacity);
        largest = std::max(largest, rows);
        const auto live = std::count_if(ranges.begin(), ranges.end(), [](const auto& r) { return r.pos < r.end; });
        for (size_t i = 0; i < ranges.size(); ++i) {
            auto& r = ranges[i];
            CHECK(r.pos == r.end || live > capacity || piece[i] > 0);
            for (const auto cut : r.cuts) CHECK(cut <= r.pos || r.pos + piece[i] <= cut);
            r.pos += piece[i];
            CHECK(r.pos <= r.end);
        }
    }
    CHECK(peak == largest);
    for (const auto& r : ranges) CHECK(r.pos == r.end);
    return 0;
}

static int checkpoint_packing() {
    using strata::program::prompt_tail_fits;
    // After the turn checkpoint, four rows fit in a slot's verifier window.
    // The last prompt token is already reserved for its own draw.
    CHECK(prompt_tail_fits(107144, 107139, 4, 0, {}));
    CHECK(!prompt_tail_fits(107144, 107138, 4, 0, {}));
    CHECK(!prompt_tail_fits(107144, 107143, 4, 0, {}));
    CHECK(!prompt_tail_fits(107144, -1, 4, 0, {}));
    // After an image the slot can read text at its existing M-RoPE positions.
    const float pixel = 1;
    std::vector<const float*> image(12);
    image[6] = &pixel;
    CHECK(prompt_tail_fits(12, 7, 4, 0, {}, &image));
    for (int i = 7; i < 12; ++i) {
        image[i] = &pixel;
        CHECK(!prompt_tail_fits(12, 7, 4, 0, {}, &image));
        image[i] = nullptr;
    }
    image.pop_back();
    CHECK(!prompt_tail_fits(12, 7, 4, 0, {}, &image));
    CHECK(prompt_tail_fits(107144, 107139, 4, 128, Counts{107128, 107139, 107144}));
    CHECK(!prompt_tail_fits(107144, 107139, 4, 128, Counts{107128, 107139, 107143}));
    CHECK(!prompt_tail_fits(107144, 107139, 4, 128, Counts{107012, 107139, 107144}));
    CHECK(!prompt_tail_fits(107144, 107139, 4, 4, Counts{107139}));
    // A text tail can take several verifier windows. Include it in neither
    // the grant nor a renewal, even if a longer peer shares the last piece.
    for (int64_t n = 1; n <= 17; ++n) {
        const int64_t cut = 98074, end = cut + n;
        const Counts cuts{cut};
        const auto at = prompt_tail_fits(end + 1, cut, 16, 0, {}) ? cut : end;
        CHECK(at == (n <= 16 ? cut : end));
        if (n <= 16) {
            CHECK(check_plan({{cut - 84, at, cuts}, {0, 128, {}}}, 3, 11008, {{84, 128}}) == 0);
            CHECK(!prompt_tail_fits(end + 1, cut, 16, 128, Counts{cut, end}));
            CHECK(prompt_tail_fits(end + 1, cut, 16, 128, Counts{cut, end + 1}));
        }
    }
    // The grant ends before decode's last input. Only the cut strictly inside this suffix counts.
    const Counts tail{13150, 196592, 201036, 201040, 201041};
    CHECK(check_plan({{196592,201040,tail}}, 3, 11008, {{4444},{4}}) == 0);
    CHECK(check_plan({{196592,201040,tail}}, 3, 4096, {{2224},{2220},{4}}) == 0);
    CHECK(check_plan({{0,32752,tail}}, 3, 11008, {{10918},{2232},{9801},{9801}}) == 0);
    CHECK(check_plan({{0,33008,tail}}, 6, 11008, {{5502},{5502},{2146},{6620},{6619},{6619}}) == 0);
    const Counts pair{8992,8996};
    CHECK(check_plan({{0,9000,pair}}, 3, 11008, {{8992},{4},{4}}) == 0);
    // A flexible peer can finish more of its grant after the checkpoint.
    const Counts cut{16372};
    CHECK(check_plan({{0,16376,cut},{0,16376,{}}}, 3, 11008, {{8186,2822},{8186,2822},{4,10732}}) == 0);
    CHECK(check_plan({{0,16376,{}},{0,16376,cut}}, 3, 11008, {{2822,8186},{2822,8186},{10732,4}}) == 0);
    CHECK(check_plan({{0,16376,cut},{0,16376,cut}}, 3, 11008,
                     {{5459,5459},{5459,5459},{5454,5454},{4,4}}) == 0);
    // Rolling admission packs only the newly admitted slots in the existing lease.
    CHECK(check_plan({{16370,16376,cut},{0,22,{}},{42,42,{}}}, 1, 256, {{2,22,0},{4,0,0}}) == 0);

    std::mt19937 rng(729);
    for (int trial = 0; trial < 500; ++trial) {
        const int stages = 1 + rng() % 4;
        const int64_t room = 1 + rng() % 11008;
        Counts pending(1 + rng() % 16);
        for (auto& n : pending) n = rng() % 90001;
        const auto take = prefill_step(pending, stages * room, rng() % 17);
        std::vector<Counts> cuts(take.size());
        std::vector<strata::program::PrefillRange> ranges;
        for (size_t i = 0; i < take.size(); ++i) {
            const int64_t start = rng() % 90001, end = start + take[i];
            cuts[i] = {start, start + (int64_t)rng() % (take[i]+1), end-4, end, end+1};
            std::sort(cuts[i].begin(), cuts[i].end());
            cuts[i].erase(std::unique(cuts[i].begin(), cuts[i].end()), cuts[i].end());
            ranges.push_back({start,end,cuts[i]});
        }
        CHECK(check_plan(ranges, stages, room) == 0);
    }
    return 0;
}

int main() {
    CHECK(checkpoint_packing() == 0);
    CHECK(rolling_feed() == 0);
    CHECK(reader_retirement() == 0);
    // A warm turn followed by two cold prefills. An already complete hit is
    // dispatched before prefill_step. The two long reads share the next step.
    CHECK(prefill_step({90866, 90714}, 8192, 0) == Counts({632, 7560}));
    CHECK(prefill_step({90866, 90714}, 8192, 1) == Counts({631, 7560}));
    CHECK(prefill_step({90866, 90714, 36}, 8192, 1) == Counts({256, 256, 36}));
    CHECK(prefill_step({64, 8192, 20}, 8192, 4) == Counts({64, 256, 20}));
    CHECK(prefill_step({8192}, 1024, 6) == Counts({1018}));
    CHECK(prefill_step({4}, 4, 4) == Counts({0}));
    CHECK(prefill_step({}, 8192, 3).empty());
    CHECK(prefill_step({0, 90000}, 8192, 0) == Counts({0,8192}));
    CHECK(prefill_step({90000, 90000}, 32768, 16) == Counts({30000,2752}));
    CHECK(prefill_step({32757}, 3 * 11008, 28) == Counts({32757}));
    CHECK(prefill_step(Counts(8, 8192), 33024, 0) == Counts({8192,8192,8192,8192,64,64,64,64}));
    CHECK(prefill_step({8192,8192,8000,8192}, 16384, 0) == Counts({8192,96,8000,96}));
    CHECK(prefill_step({9,9,9}, 11, 0) == Counts({9,1,1}));
    CHECK(prefill_step({9,9,9}, 11, 1) == Counts({5,3,2}));
    {
        // Eight uncached histories on three stages. Even after charging
        // for six active decoders, the first reply needs only three grants.
        Counts left(8, 98073);
        for (int round = 0; round < 3; ++round) {
            const auto take = prefill_step(left, 33024, 24);
            CHECK(std::accumulate(take.begin(), take.end(), int64_t{}) == 33000);
            CHECK(take[0] == 32691 && std::ranges::min(take) > 0);
            for (size_t i = 0; i < left.size(); ++i) left[i] -= take[i];
        }
        CHECK(left.front() == 0 && left.back() < 98073);
    }
    using strata::program::prefill_pieces;
    using strata::program::prefill_offer;
    using strata::program::prefill_shape;
    // A narrower lease can leave enough expert weights on the cards.
    auto payload = [](int64_t w) { return std::max<int64_t>(0, w - 7000); };
    CHECK(prefill_shape({{0,32757,{}}}, {}, 3, 11008, payload).parts == 8);
    CHECK(prefill_shape({{0,33024,{}}}, {98118-33024}, 3, 11008, payload).parts == 6);
    CHECK(prefill_shape({{0,33024,{}}}, {196236-33024}, 3, 11008, payload).parts == 4);
    // More copies can still finish sooner when compute hides them. A
    // slower link moves the minimum to six pieces, then three.
    using strata::program::prefill_transfer_rows;
    auto split = [&](double gbps) {
        return prefill_shape({{0,32757,{}}}, {}, 3, 11008, [&](int64_t) {
            return prefill_transfer_rows(3600000000ULL, gbps, true);
        });
    };
    CHECK(split(6.7).parts == 8 && split(6.7).offer == 11008);
    CHECK(split(4.6).parts == 6 && split(2.0).parts == 3);
    CHECK(prefill_transfer_rows(3600000000ULL, 10, false) == 3000);
    CHECK(prefill_transfer_rows(3600000000ULL, 10, true) == 2400);
    CHECK(prefill_shape({{0,32757,{}}}, {}, 3, 11008, [](int64_t w) { return w + 1024; }).parts == 8);
    CHECK(prefill_shape({{0,32757,{}}}, {}, 3, 11008, [](int64_t w) { return w < 6000 ? -1 : 0; }).parts == 5);
    CHECK(prefill_shape({{0,32757,{}}}, {}, 3, 11008, [](int64_t) { return 0u; }).parts == 8);
    CHECK(prefill_shape({{0,33024,{}}}, {}, 3, 11008, payload).parts == 8);
    const Counts turns{13150,106000,106996}, cut{16372};
    const auto mixed = prefill_shape({{0,33008,turns}}, {}, 3, 11008, payload);
    CHECK(mixed.parts == 9 && mixed.offer == 11008);
    CHECK(prefill_shape({{0,33024,turns}}, {107000-33024}, 3, 11008, payload).parts == 5);
    CHECK(prefill_shape({{33024,66032,turns}}, {}, 3, 11008, payload).parts == 8);
    CHECK(prefill_shape({{0,16376,cut},{0,16376,{}}}, {}, 3, 11008, payload).parts == 8);
    using strata::program::prefill_completion;
    {
        // The first half of a 6,770-row reader is in flight. The next
        // handoff finishes it, while seven fresh 8K prompts cannot finish.
        const std::vector<Counts> steps{{3385}, {6770}, {7800, 8100}};
        auto finish = [](int64_t end) { return end >= 6770; };
        CHECK(prefill_completion(steps, 1, 1, finish) == 2);
        CHECK(prefill_completion(steps, 2, 0, finish) == 2);
        CHECK(prefill_completion(steps, 3, 1, finish) == 3);
        auto later = [](int64_t end) { return end >= 8100; };
        CHECK(prefill_completion(steps, 1, 1, later) == 0);
        CHECK(prefill_completion(steps, 1, 2, later) == 3);
        CHECK(prefill_completion(steps, 2, 1, later) == 3);
        CHECK(prefill_completion(steps, 3, 1, [](auto) { return false; }) == 0);
    }
    // One reader is already on the next card when seven short prompts
    // arrive. Every piece must fit the original 256-row workspace.
    CHECK(prefill_offer(768, 256, 3, 80) == 688);
    CHECK(prefill_offer(768 - 28, 256, 3, 80) == 660);
    CHECK(prefill_offer(768 - 28, 256, 1, 80) == 256);
    CHECK(prefill_offer(768, 256, 3, 768) == 256);
    CHECK(prefill_offer(20, 256, 3, 0) == 20);
    CHECK(prefill_offer(0, 256, 3, 0) == 0);
    {
        const Counts burst{84,79,78,79,76,79,81};
        const auto take = prefill_step(burst, prefill_offer(33024 - 28, 256, 3, 80), 0);
        CHECK(take == burst);
        std::vector<strata::program::PrefillRange> ranges;
        for (auto n : take) ranges.push_back({0, n, {}});
        Counts rows, cursor(take.size());
        prefill_pieces(ranges, 1, 256, [&](size_t piece, size_t slot, int64_t pos, int64_t n) {
            if (piece == rows.size()) rows.push_back(0);
            if (pos != cursor[slot]) std::abort();
            cursor[slot] += n;
            rows[piece] += n;
        });
        CHECK(rows == Counts({188,184,184}) && cursor == burst);
    }
    // An arrival after any piece can resume both readers at that exact offset.
    for (const int64_t n : {4096, 8192, 24576, 32768}) {
        Counts rows, progress(2);
        auto peak = prefill_pieces({{0,n/2,{}}, {0,n/2,{}}}, 3, 11008,
            [&](size_t piece, size_t slot, int64_t pos, int64_t size) {
                if (piece == rows.size()) rows.push_back(0);
                rows[piece] += size;
                if (pos != progress[slot]) std::abort();
                progress[slot] += size;
            });
        CHECK(progress == Counts({n/2,n/2}));
        CHECK(peak == *std::max_element(rows.begin(), rows.end()) && peak <= 11008);
        CHECK(rows.size() == (size_t)std::min<int64_t>(3, n / 4096));
        if (n == 24576) CHECK(rows == Counts({8192,8192,8192}));
    }
    const Counts cuts{100, 1025, 4224, 8000};
    Counts ends;
    CHECK(prefill_pieces({{100,6000,cuts}}, 1, 4096,
        [&](size_t, size_t, int64_t a, int64_t n) { ends.push_back(a+n); }) <= 4096);
    CHECK(ends.back() == 6000 && std::count(ends.begin(),ends.end(),1025) == 1 &&
          std::count(ends.begin(),ends.end(),4224) == 1);
    CHECK(strata::program::slot_kv::reserve(90000,32768,4,262144) == 90004);
    using strata::core::replay_shape;
    using strata::kernels::GdnIndex;
    using strata::program::ReadyBatch;
    const int a[] = {0,0,0,3,3,3}, b[] = {9,9,9,1,1,1}, c[] = {0,0,3,3,3,3};
    CHECK(replay_shape(a,6,0,false) == replay_shape(b,6,0,false));
    CHECK(replay_shape(a,6,0,false) != replay_shape(c,6,0,false));
    CHECK(replay_shape(a,6,0,true) == replay_shape(c,6,0,true));

    // Every ordered partition of 1..16 tokens into requests of width 1..4.
    // Same storage for proposed, accepted and slot-read tokens, no empty runs.
    std::set<std::vector<int>> shapes, shared_shapes;
    int layouts = 0, widths[16] = {};
    ReadyBatch::Request out[16];
    auto visit = [&](auto&& self, int k, int n) -> int {
        if (n) {
            ++layouts;
            ReadyBatch scheduler(16);
            CHECK(scheduler.plan(out,16,1,1,[&](int i,int){ return i < k ? widths[i] : 0; }) == k);
            int ids[16], used = 0;
            for (int i = 0; i < k; ++i) {
                CHECK(out[i].slot == i && out[i].rows == widths[i]);
                std::fill_n(ids + used, widths[i], i);
                used += widths[i];
            }
            CHECK(used == n);
            for (bool mode : {false, true}) {
                shapes.insert(replay_shape(ids,n,mode,true));
                shared_shapes.insert(replay_shape(ids,n,mode,true,true));
            }
            int32_t layout[GdnIndex::reserved(16)];
            GdnIndex::pack(layout, ids, n, 32);
            auto idx = GdnIndex::view(nullptr,layout,n);
            CHECK(*idx.hbase == 32 && idx.rows == n && idx.first[0] == 0);
            for (int i = 0; i < k; ++i) {
                CHECK(idx.first[i+1] - idx.first[i] == widths[i]);
                for (int t = idx.first[i]; t < idx.first[i+1]; ++t)
                    CHECK(idx.begin[t] == idx.first[i] && idx.slots[t] == i);
            }
            for (int i = k; i <= n; ++i) CHECK(idx.first[i] == n);
            CHECK(scheduler.plan(out,16,2,2,[&](int i,int){ return i < k ? 1 : 0; }) == 0);
            scheduler.complete(ids,n);
            CHECK(scheduler.plan(out,16,3,0,[&](int i,int){ return i < k ? 1 : 0; }) == 0);
        }
        for (int w = 1; w <= 4 && n+w <= 16; ++w) {
            widths[k] = w;
            CHECK(self(self,k+1,n+w) == 0);
        }
        return 0;
    };
    CHECK(visit(visit,0,0) == 0);
    CHECK(layouts == 42743 && shapes.size() == 32 && shared_shapes.size() == 16);
    {
        using strata::program::busy_mtp_decode;
        using strata::program::mtp_min_p;
        struct Slot { bool active = true, stop = false, rd_on = false; };
        Slot slots[5];
        slots[4].active = false;
        CHECK(busy_mtp_decode(slots));
        slots[3].stop = true;
        CHECK(!busy_mtp_decode(slots));
        slots[3].stop = false;
        slots[4] = {true, false, true};
        CHECK(!busy_mtp_decode(slots));
        CHECK(mtp_min_p(0.7f, false, true) == 1.0f);
        CHECK(mtp_min_p(0.5f, false, true) == 1.0f);
        CHECK(mtp_min_p(0.7f, false, false) == 0.7f);
        CHECK(mtp_min_p(0.7f, true, true) == 0.7f);
        CHECK(mtp_min_p(0.0f, false, true) == 0.0f);
        CHECK(mtp_min_p(1.0f, false, true) == 1.0f);
        // A smaller slot fills the remaining row. The skipped sampled
        // chain gets the next pass intact even after slot zero completes.
        ReadyBatch batch(3);
        auto width = [](int slot, int budget) {
            if (slot == 1 && budget < 3) return ReadyBatch::defer;
            return slot == 2 ? 1 : 3;
        };
        CHECK(batch.plan(out,4,1,5,width) == 2);
        CHECK(out[0].slot == 0 && out[0].rows == 3 && out[1].slot == 2 && out[1].rows == 1);
        CHECK(batch.available(1));
        const int done[] = {0,0,0,2};
        batch.complete(done,4);
        CHECK(batch.plan(out,4,2,5,width) == 2);
        CHECK(out[0].slot == 1 && out[0].rows == 3);
    }
    ReadyBatch ready(5);
    auto width = [](int i,int) { return 4-i; };
    CHECK(ready.plan(out,16,1,5,width) == 4);
    for (int i=0; i<4; ++i) CHECK(out[i].slot == i && out[i].rows == 4-i);
    CHECK(ready.plan(out,16,2,5,[](int,int){return 3;}) == 1 && out[0].slot == 4);
    const int completed[] = {0,0,1,2,3};
    ready.complete(completed,5);
    CHECK(ready.plan(out,8,3,5,[](int i,int){return i == 2 ? -1 : 3;}) == -1);
    CHECK(ready.plan(out,8,3,5,width) == 3);
    CHECK(out[2].slot == 2 && out[2].rows == 1);
    ready.complete(completed,4);
    CHECK(ready.plan(out,1,4,5,width) == 1 && out[0].slot == 3);
    CHECK(!ready.available(4));
    std::mt19937 rng(42);
    for (int trial = 0; trial < 1000; ++trial) {
        Counts pending(1 + rng() % 12);
        for (auto& v : pending) v = 1 + rng() % 262144;
        const auto active = 12 - (int)pending.size();
        for (int step = 0; !pending.empty(); ++step) {
            CHECK(step < 1024);
            auto take = prefill_step(pending, 8192, active);
            CHECK(std::accumulate(take.begin(), take.end(), int64_t{0}) + active <= 8192);
            for (size_t i = 0; i < pending.size(); ++i) {
                CHECK(take[i] > 0 && take[i] <= pending[i]);
                pending[i] -= take[i];
            }
            pending.erase(std::remove(pending.begin(), pending.end(), 0), pending.end());
        }
    }
    std::puts("prefill_step_test: OK");
}
