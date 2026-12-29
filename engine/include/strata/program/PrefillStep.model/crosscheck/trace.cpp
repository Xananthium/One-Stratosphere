// Record the shipped planner and pipeline controller. The callbacks model
// a pending arrival, a failed launch or a failed final GPU drain.
#include "strata/program/prefill_step.hpp"
#include "strata/prefill/pieces.hpp"
#include <iostream>
#include <stdexcept>

using Counts = std::vector<int64_t>;
static void dump(const Counts& v) {
    std::cout << "<<";
    for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
    std::cout << ">>";
}

int main() {
    int count, budget, decode, stages, room, stop, fail;
    while (std::cin >> count >> budget >> decode >> stages >> room >> stop >> fail) {
        Counts q(count), base(count), cursor(count);
        std::vector<Counts> cuts(count), pieces;
        for (int i = 0; i < count; ++i) {
            int n;
            std::cin >> q[i] >> base[i] >> n;
            for (int j = 0; j < n; ++j) {
                int c;
                std::cin >> c;
                cuts[i].push_back(base[i]+c);
            }
        }
        auto grant = strata::program::prefill_step(q, budget, decode);
        std::vector<strata::program::PrefillRange> ranges;
        for (int i = 0; i < count; ++i) ranges.push_back({base[i],base[i]+grant[i],cuts[i]});
        auto peak = strata::program::prefill_pieces(std::move(ranges), stages, room,
            [&](size_t p, size_t i, int64_t pos, int64_t n) {
                if (p == pieces.size()) pieces.emplace_back(count,0);
                if (pos != base[i] + cursor[i] || pieces[p][i] || n < 1)
                    throw std::logic_error("duplicate, empty or noncontiguous slice");
                pieces[p][i] = n;
                cursor[i] += n;
            });
        int attempts = 0, drained = 0;
        using strata::prefill::Tail;
        auto committed = strata::prefill::run_pieces(pieces,
            [&](size_t) { return ++attempts != fail; },
            [&](size_t sent) { return sent == (size_t)stop; },
            [&](bool) { ++drained; return fail == -1 ? Tail::failed : Tail::drained; });
        std::cout << "<<";
        dump(grant);
        std::cout << ",<<";
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (i) std::cout << ",";
            dump(pieces[i]);
        }
        std::cout << ">>," << peak << "," << attempts << "," << drained << "," << committed << ">>\n";
    }
}
