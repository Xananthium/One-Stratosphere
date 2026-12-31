// Synthetic CPU rows only. Check the raw file offsets independently of the writer.
#include "strata/core/gate6_stats.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using strata::core::Gate6Stats;
using strata::core::Gate6Survey;
using namespace std::chrono_literals;
constexpr uint64_t binding = 0x0102030405060708ull;
constexpr int low = 320, width = 10240, matrix = low * low;
constexpr int stride = low + matrix + width;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); ++failures; } } while (0)

template<class Writer, int gates, uint64_t checkpoint>
void test_writer(const fs::path& dir, const char* name, const char* magic) {
    constexpr int elements = gates * stride + (gates - 1) * matrix;
    constexpr uint64_t seed = checkpoint - 3;
    const auto file = dir / name;
    std::string err;
    std::vector<std::array<float, low + width>> row(gates);
    const float* sample[gates];
    for (int g = 0; g < gates; ++g) {
        sample[g] = row[g].data();
        row[g][0] = float(g + 1);
        row[g][low - 1] = -2;
        row[g][low] = 1.25f;
        row[g][low + width - 1] = -float(g + 3);
    }
    {
        Writer stats(dir.string(), binding);
        CHECK(stats.start(err));
        CHECK(!stats.offer(nullptr));
        sample[gates - 1] = nullptr;
        CHECK(!stats.offer(sample));
        sample[gates - 1] = row.back().data();
        CHECK(stats.offer(sample));
    }
    auto count = [&]() {
        std::ifstream f(file, std::ios::binary);
        uint64_t n = 0;
        f.seekg(16).read(reinterpret_cast<char*>(&n), 8);
        return n;
    };
    CHECK(!fs::exists(file));  // No tiny first checkpoint, even on shutdown.
    // Seed zero rows. Three accepted rows should cause a live checkpoint.
    {
        std::ofstream f(file, std::ios::binary);
        f.write(magic, 8).write(reinterpret_cast<const char*>(&binding), 8);
        f.write(reinterpret_cast<const char*>(&seed), 8);
        f.seekp(24 + 8 * elements - 1).put(0);
    }
    auto replace = [&](size_t pos, auto value) {
        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(f.seekp(pos).write(reinterpret_cast<const char*>(&value), sizeof(value)));
    };
    {
        Writer stats(dir.string(), binding);
        CHECK(stats.start(err));
        CHECK(stats.offer(sample));
        CHECK(stats.offer(sample));
    }
    CHECK(count() == seed);  // Shutdown one row short must leave the seed untouched.
    {
        std::ofstream(file.string() + ".tmp.0") << "partial checkpoint";
        Writer stats(dir.string(), binding);
        CHECK(stats.start(err));
        CHECK(stats.offer(sample));
        row.back().back() = std::numeric_limits<float>::infinity();
        CHECK(stats.offer(sample));  // cannot partially update any gate
        row.back().back() = -float(gates + 2);
        CHECK(stats.offer(sample));
        CHECK(stats.offer(sample));
        for (int i = 0; i < 1000 && count() != checkpoint; ++i) std::this_thread::sleep_for(2ms);
        CHECK(count() == checkpoint);
        CHECK(stats.offer(sample));  // flushed at shutdown
    }
    CHECK(count() == checkpoint + 1);
    fs::remove(file.string() + ".tmp.0");
    CHECK(fs::file_size(file) == 24 + 8 * elements);
#ifndef _WIN32
    using P = fs::perms;
    CHECK((fs::status(file).permissions() & P::mask) == (P::owner_read | P::owner_write));
#endif
    for (const auto& entry : fs::directory_iterator(dir)) CHECK(entry.path() == file);
    {
        std::ifstream f(file, std::ios::binary);
        char header[16];
        CHECK(f.read(header, sizeof(header)));
        CHECK(std::memcmp(header, magic, 8) == 0);
        CHECK(std::memcmp(header + 8, "\10\7\6\5\4\3\2\1", 8) == 0);
        std::vector<double> data(elements);
        CHECK(f.seekg(24).read(reinterpret_cast<char*>(data.data()), 8 * elements));
        for (int g = 0; g < gates; ++g) {
            const double* sums = data.data() + g * stride;
            const double* outer = sums + low;
            const double* squares = outer + matrix;
            CHECK(sums[0] == 4 * (g + 1) && sums[low - 1] == -8);
            CHECK(outer[0] == 4 * (g + 1) * (g + 1));
            CHECK(outer[low - 1] == -8 * (g + 1) && outer[(low - 1) * low] == outer[low - 1]);
            CHECK(squares[0] == 6.25 && squares[width - 1] == 4 * (g + 3) * (g + 3));
            if (g + 1 < gates) {
                const double* pair = data.data() + gates * stride + g * matrix;
                CHECK(pair[low - 1] == -8 * (g + 1) && pair[(low - 1) * low] == -8 * (g + 2));
            }
        }
    }
    // Saturate the ring from several producers. Dropping whole samples is fine.
    {
        Writer stats(dir.string(), binding);
        CHECK(stats.start(err));
        std::thread threads[4];
        for (auto& t : threads)
            t = std::thread([&] { for (int i = 0; i < 64; ++i) stats.offer(sample); });
        for (auto& t : threads) t.join();
    }
    const auto n = count();
    CHECK(n > checkpoint + 1 && n <= checkpoint + 1 + 256);
    {
        std::ifstream f(file, std::ios::binary);
        double last = 0;
        CHECK(f.seekg(-8, std::ios::end).read(reinterpret_cast<char*>(&last), 8));
        CHECK(last == 4 * double(n - seed));
    }
    auto refused = [&](uint64_t key) {
        Writer stats(dir.string(), key);
        err.clear();
        CHECK(!stats.start(err) && err.find(name) != std::string::npos);
    };
    refused(binding + 1);
    CHECK(count() == n);
    replace(0, 'X');
    refused(binding);
    replace(0, magic[0]);
    replace(24 + 8 * (low + 1), 1.0);  // asymmetric outer product
    refused(binding);
    replace(24 + 8 * (low + 1), 0.0);
    replace(24 + 8 * (elements - 1), 1e30);  // impossible cross moment
    refused(binding);
    replace(24 + 8 * (elements - 1), std::numeric_limits<double>::quiet_NaN());
    refused(binding);
    replace(24 + 8 * (elements - 1), 4 * double(n - seed));
    std::ofstream(file, std::ios::binary | std::ios::app).put('x');
    refused(binding);
    fs::resize_file(file, 24 + 8 * elements - 1);
    refused(binding);
    fs::remove_all(dir);
}

int main() {
    static_assert(Gate6Stats::checkpoint_due(2176));
    static_assert(!Gate6Survey::checkpoint_due(128));
    static_assert(Gate6Survey::checkpoint_due(1792) && Gate6Survey::checkpoint_due(2048));
    static_assert(!Gate6Survey::checkpoint_due(2304) && Gate6Survey::checkpoint_due(4096));
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("strata_gate6_" + std::to_string(id));
    test_writer<Gate6Stats, 5, 128>(dir, "stats.bin", "OSG6STA1");
    test_writer<Gate6Survey, 28, 256>(dir, "survey.bin", "OSG6SV01");
    if (!failures) std::puts("gate6_stats_test: OK");
    return failures ? 1 : 0;
}
