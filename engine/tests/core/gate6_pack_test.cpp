// Exercise the offline OSG6Q801 layout and the CUDA lookup table on CPU.
#include "strata/core/gate6.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

namespace fs = std::filesystem;
using strata::core::Gate6Pack;
using strata::core::Gate6Set;
constexpr int width = 10240, keep = 1024;
constexpr int rows = 6 * (320 + width) + width, slots = rows + keep;
constexpr const char* names[] = {"45-attn.g6", "45-ffn.g6", "46-attn.g6", "46-ffn.g6", "47-attn.g6"};
static_assert(Gate6Set::count == 5 && Gate6Set::bytes == (slots + width) * sizeof(float));
static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); ++failures; } } while (0)

int main() {
    const auto off = Gate6Set::read(nullptr, nullptr);
    CHECK(!off.enabled && off.error.empty() && off.learn.empty() && off.survey.empty());
    CHECK(off.sample_count() == 5 && off.pack_offset() == 0);
    const auto survey = Gate6Set::read(nullptr, nullptr, "survey");
    CHECK(!survey.enabled && survey.learn.empty() && survey.survey == "survey");
    CHECK(survey.sample_count() == 28 && survey.sample_first() == 34);
    CHECK(survey.sample_index(33, 1) < 0 && survey.sample_index(34, 0) == 0);
    CHECK(survey.sample_index(47, 1) == 27 && survey.sample_index(48, 0) == 28);
    CHECK(survey.pack_offset() == 22);
    for (int i = 0; i < survey.sample_count(); ++i)
        CHECK(survey.pack_offset() + Gate6Set::index(34 + i / 2, i % 2) == i);
    const auto train = Gate6Set::read("", "learn");
    CHECK(!train.enabled && train.error.empty() && train.learn == "learn");

    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("strata_gate6_pack_" + std::to_string(id));
    if (!fs::create_directory(dir)) return 1;
    std::vector<float> data(slots);
    std::vector<float> reverse(width);
    for (int j = 0; j < keep; ++j) {
        const int row = j == keep - 1 ? width - 1 : 10 * j;
        data[rows + j] = float(row);
        reverse[row] = float(j + 1);
    }
    auto write_pack = [&](int i) {
        const uint64_t matrix = 0x1234567800000000ull + i;
        const uint64_t hash = Gate6Pack::fingerprint(data.data(), slots * sizeof(float));
        std::ofstream f(dir / names[i], std::ios::binary);
        f.write("OSG6Q801", 8);
        f.write(reinterpret_cast<const char*>(&matrix), 8);
        f.write(reinterpret_cast<const char*>(&hash), 8);
        f.write(reinterpret_cast<const char*>(data.data()), slots * sizeof(float));
        f.close();
        CHECK(f.good());
    };
    auto refused = [&](int i) {
        const auto set = Gate6Set::read(dir.string().c_str(), nullptr);
        CHECK(!set.enabled && set.error.find(names[i]) != std::string::npos);
    };
    for (int i = 0; i < 5; ++i) {
        refused(i);  // A partial prefix must never enable approximation.
        data[0] = float(i + 1);
        write_pack(i);
    }
    const auto set = Gate6Set::read(dir.string().c_str(), "learn");
    CHECK(set.enabled && set.error.empty() && set.learn == "learn");
    // Python FNV-1a of struct.pack("<5Q", *payload_checksums) in label order.
    CHECK(set.identity == 0xd91c8291fd8bc9fdull);
    const auto both = Gate6Set::read(dir.string().c_str(), "learn", "survey");
    CHECK(both.enabled && both.identity == set.identity && both.learn == set.learn);
    CHECK(both.sample_count() == 28 && both.sample_index(47, 0) == 26);
    for (int i = 0; i < 5; ++i) {
        CHECK(Gate6Set::index(45 + i / 2, i % 2) == i);
        const auto& pack = set.packs[i];
        CHECK(pack.matrix == 0x1234567800000000ull + i);
        data[0] = float(i + 1);
        auto expected = data;
        expected.insert(expected.end(), reverse.begin(), reverse.end());
        CHECK(pack.table == expected);
    }

    const auto file = dir / names[4];
    std::ofstream(file, std::ios::binary | std::ios::app).put('x');
    refused(4);
    fs::resize_file(file, 24 + slots * sizeof(float) - 1);
    refused(4);
    fs::resize_file(file, 23);
    refused(4);
    for (int offset : {0, 24}) {  // Bad magic, then a finite factor with stale checksum.
        write_pack(4);
        std::fstream(file, std::ios::binary | std::ios::in | std::ios::out).seekp(offset).put('x');
        refused(4);
    }

    // Refresh the checksum so malformed values reach the semantic checks.
    auto invalid = [&](int pos, float value) {
        const float old = data[pos];
        data[pos] = value;
        write_pack(4);
        refused(4);
        data[pos] = old;
    };
    invalid(0, std::numeric_limits<float>::quiet_NaN());
    invalid(rows - 1, std::numeric_limits<float>::infinity());
    invalid(rows, -1);
    invalid(rows + 1, 0);       // duplicate
    invalid(rows + 1, 21);      // unsorted
    invalid(rows + 1, 1.5f);
    invalid(slots - 1, width);
    invalid(slots - 1, std::numeric_limits<float>::quiet_NaN());
    fs::remove_all(dir);
    if (!failures) std::puts("gate6_pack_test: OK");
    return failures ? 1 : 0;
}
