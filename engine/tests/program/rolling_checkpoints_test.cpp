#include "strata/core/conversation_cache.hpp"
#include "strata/program/rolling_checkpoints.hpp"

#include <cstdio>

using Checkpoint = strata::core::ConversationCheckpoint;
using Lengths = std::vector<size_t>;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    constexpr int32_t turn = 42;
    std::vector<int32_t> prompt(512, 0);
    prompt[0] = turn;
    std::vector<Checkpoint> checks;
    size_t released = 0;
    auto append = [&](size_t n, bool pinned = false) {
        auto& c = checks.emplace_back();
        c.ids.assign(prompt.begin(), prompt.begin() + n);
        c.pinned = pinned;
        c.stage_parts.resize(2);
        c.stage_parts.back().used = n;
    };
    auto retain = [&](size_t cap) {
        strata::program::limit_rolling_checkpoints(checks, cap, prompt, turn, [&](Checkpoint&&) { ++released; });
        Lengths positions;
        for (const auto& c : checks) positions.push_back(c.ids.size());
        return positions;
    };

    // A sequence of individual steps must keep making progress after reaching the limit.
    for (size_t n = 1; n <= 10; ++n) {
        append(n);
        retain(3);
    }
    CHECK(retain(3) == Lengths({8, 9, 10}));
    CHECK(released == 7);

    // A long system prompt has periodic checkpoints before its actual root.
    prompt[12] = turn;
    append(12);
    append(14, true);
    for (size_t n = 20; n < 500; n += 5) {
        prompt[n] = prompt[n + 2] = turn;
        append(n);
        retain(5);
        append(n + 2);
        append(n + 3);
        CHECK(retain(5) == Lengths({12, 14, n, n + 2, n + 3}));
        CHECK(checks[1].pinned);
        for (const auto& c : checks) CHECK(c.stage_parts.back().used == c.ids.size());
    }
    CHECK(retain(3) == Lengths({12, 14, 498}));
    checks[1].pinned = false;
    CHECK(retain(2) == Lengths({12, 498}));
    CHECK(retain(1) == Lengths({498}));
    CHECK(retain(0).empty());

    // A full slot of turn cuts alone must also rotate.
    for (size_t n = 10; n <= 50; n += 10) {
        prompt[n] = turn;
        append(n);
        retain(3);
    }
    CHECK(retain(3) == Lengths({10, 40, 50}));
}
