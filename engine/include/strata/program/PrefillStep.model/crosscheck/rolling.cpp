// Drive both production controller functions. Promises substitute for the
// two downstream workers, with the last held until a scripted poll.
#include "strata/prefill/pieces.hpp"
#include <deque>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace strata::prefill;

static void dump(const auto& ids) {
    std::cout << "<<";
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << ">>";
}

struct Cancel {};

int main() {
    int initial, busy, reject, fail;
    std::string script;
    while (std::cin >> initial >> script >> busy >> reject >> fail) {
        std::deque<int> pieces;
        for (int id = 1; id <= initial; ++id) pieces.push_back(id);
        int next = initial;
        std::vector<int> issued;
        std::vector<const int*> borrowed;
        std::future<bool> first, last;
        std::promise<bool> tail;
        std::string err;
        const std::string failure = "tail failed";
        Handoff chain[] = {{first, failure}, {last, failure}};
        size_t offers = 0, events = 0, resume = 0;

        std::cout << "[initial |-> " << initial << ", steps |-> <<";
        auto record = [&](const char* kind, size_t arg) {
            if (events) std::cout << ",";
            if (++events > 64) throw std::logic_error("controller did not settle");
            std::cout << "<<<<\"" << kind << "\"," << arg << ">>,";
            dump(pieces);
            std::cout << ",";
            dump(issued);
            std::cout << ">>";
            for (size_t i = 0; i < issued.size(); ++i)
                if (borrowed[i] != &pieces.at(i) || issued[i] != pieces[i])
                    throw std::logic_error("borrowed piece changed");
        };
        auto join = [&] {
            if (first.valid()) first.get();
            if (last.valid()) {
                tail.set_value(true);
                last.get();
            }
        };
        auto launch = [&](size_t i) {
            if (i+1 == (size_t)reject) {
                record("reject", i+1);
                return false;
            }
            issued.push_back(pieces.at(i));
            borrowed.push_back(&pieces[i]);
            record("launch", i+1);
            join();  // Stage zero took the next piece before retiring the previous handoff.
            std::promise<bool> ready;
            first = ready.get_future();
            ready.set_value(true);
            tail = std::promise<bool>();
            last = tail.get_future();
            return true;
        };
        auto offer = [&](size_t sent) {
            const char action = offers < script.size() ? script[offers++] : '0';
            if (action == 'x') {
                record("throw", sent);
                throw Cancel{};
            }
            if (action == '1' || action == '2') {
                pieces.resize(sent);
                for (int i = 0; i < action - '0'; ++i) pieces.push_back(++next);
            }
            if (action == 'i' || action == 'j' || action == 'a') {
                const auto start = pieces.size();
                pieces.push_back(++next);
                if (action == 'j') pieces.push_back(++next);
                if (action != 'a') resume = serve_next(pieces, sent, start, resume);
            }
            if (action == 'f' && sent < pieces.size()) pieces.resize(sent+1);
            if (action == 'g' && sent + 2 < pieces.size()) pieces.resize(sent+2);
            record(action == 's' ? "close" : "offer", sent);
            return action == 's';
        };
        auto wait = [&](bool closing) {
            if (!closing && busy > 0) --busy;
            else tail.set_value(!fail);
            const Tail result = wait_tail(chain, closing, err);
            if (first.valid() || last.valid() != (result == Tail::busy) ||
                (err == failure) != (result == Tail::failed))
                throw std::logic_error("invalid handoff result");
            record(result == Tail::busy ? "busy" : result == Tail::failed ? "failed" : "drain", closing);
            return result;
        };
        size_t committed = 0;
        try {
            committed = run_pieces(pieces, launch, offer, wait);
        } catch (const Cancel&) {}
        if (committed && (first.valid() || last.valid())) throw std::logic_error("early commit");
        join();  // Simulate the caller's cleanup on failure or exception.
        std::cout << ">>, committed |-> " << committed << "]\n";
    }
}
