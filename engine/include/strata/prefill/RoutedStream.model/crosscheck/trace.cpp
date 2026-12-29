// Each row is one CPU run of issue_walk. Drive the copy FIFO and the fused
// consumer synchronously at idle points. Submit waits before giving slots back.
#include "../../routed_stream.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

namespace rs = strata::prefill::routed_stream;
struct Entry { int l, e, job; };

static void tuple(const std::vector<size_t>& v) {
    std::cout << "<<";
    for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
    std::cout << ">>";
}

static void trace(const std::string& kinds, size_t ring, int depth, int reveal, size_t cancel, size_t width) {
    std::vector<Entry> seq;
    std::vector<int32_t> counts;
    std::vector<size_t> kind, sent, slots(ring), released(ring), prefix;
    std::vector<size_t> events(ring);
    std::vector<int> used(ring);
    for (size_t s = 0; s < ring; ++s) used[s] = int(s);
    for (char c : kinds) {
        seq.push_back({0, (int) seq.size(), c == '2' ? 0 : -1});
        counts.push_back(c == '1');
        kind.push_back(c - '0');
    }
    rs::RouteGate gate;
    gate.reset(1, (int32_t) seq.size());
    std::atomic<size_t> issued{0};
    size_t refill = 0, completed = 0, first = 0, consumed = 0, wait = 0;
    int tick = 0;
    std::string phase = "poll";
    bool pending = false, initial = true;
    std::cout << "<<";
    tuple(kind);
    std::cout << "," << ring << "," << depth << ",<<";
    auto landed = [&] { return completed ? sent[completed-1] : 0; };
    auto log = [&](const std::string& next) {
        phase = next;
        std::cout << (initial ? "" : ",") << "<<" << (gate.published(0) ? "TRUE" : "FALSE")
                  << ",\"" << phase << "\",";
        tuple(sent);
        std::cout << ",";
        tuple(slots);
        std::cout << ",";
        tuple(released);
        std::cout << "," << refill << "," << landed() << ",";
        tuple(prefix);
        std::cout << ",<<" << first << "," << consumed << "," << wait << ">>>>";
        initial = false;
    };
    // publish runs before the atomic store. Sample at the next entry or return.
    auto sync = [&] {
        if (issued.load(std::memory_order_acquire) != prefix.size()) throw std::logic_error("issued");
        if (pending) log("poll");
        pending = false;
    };
    auto advance = [&] {
        if (tick++ == reveal) {
            gate.publish(0, counts.data());
            log(phase);
        }
    };
    auto step = [&] {
        size_t end = std::min(seq.size(), consumed + width);
        if (end > consumed && issued.load(std::memory_order_acquire) >= end) {
            first = consumed;
            size_t through = prefix.at(end-1);
            wait = rs::batch_has_copy(first, through) ? slots.at((through-1) % ring) : 0;
            rs::release_batch(first, through, ring, prefix, used.data(), [&](int s) {
                events.at(s) = through;
                return true;
            });
            for (size_t s = 0; s < ring; ++s) released[s] = events.at(used[s]);
            consumed = end;
        } else if (completed < sent.size()) {
            ++completed;
        } else {
            throw std::logic_error("no progress");
        }
        log(phase);
    };
    auto ops = rs::make_ops(
        [&] {
            if (phase == "poll") log("check");  // Staged entries bypass unrouted.
            return consumed;
        },
        [&] { return cancel && sent.size() == cancel; },
        [&](int sl) { return slots.at(sl) <= landed(); },
        [&](const Entry& en) { sync(); advance(); return en.job < 0; },
        [&](size_t k, int sl) {
            refill = slots.at(sl) ? released.at(sl) : 0;
            slots.at(sl) = k+1;
            sent.push_back(k+1);
            log("queued");
        },
        [&] { log("poll"); advance(); step(); });
    auto result = rs::issue_walk(seq, ring, depth, issued, ops,
        [&](int l, int e) {
            bool skip = gate.unrouted(l, e);
            log(skip ? "drop" : "check");
            return skip;
        },
        [&](size_t k, size_t last, bool drop) {
            if (k != prefix.size() || drop != (phase == "drop")) throw std::logic_error("publish");
            prefix.push_back(last);
            pending = true;
        });
    sync();
    if (result.stopped) log("stop");
    else while (consumed < seq.size() || completed < sent.size()) step();
    std::cout << ">>>>\n";
}

int main() {
    std::string kinds;
    size_t ring, cancel, width;
    int depth, reveal;
    while (std::cin >> kinds >> ring >> depth >> reveal >> cancel >> width)
        trace(kinds, ring, depth, reveal, cancel, width);
}
