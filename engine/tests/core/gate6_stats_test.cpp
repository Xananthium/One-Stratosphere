// Synthetic CPU rows only. Check the raw file offsets independently of the writer.
#include "strata/core/gate6_stats.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using strata::core::Gate6Stats;
using namespace std::chrono_literals;
constexpr uint64_t binding = 0x0102030405060708ull;
constexpr int low = 320, width = 10240, matrix = low * low;
constexpr int stride = low + matrix + width, elements = 5 * stride + 4 * matrix;
static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); ++failures; } } while (0)

int main() {
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("strata_gate6_" + std::to_string(id));
    const auto file = dir / "stats.bin";
    std::string err;
    float row[5][low + width] = {};
    const float* sample[5];
    for (int g = 0; g < 5; ++g) {
        sample[g] = row[g];
        row[g][0] = float(g + 1);
        row[g][low - 1] = -2;
        row[g][low] = 1.25f;
        row[g][low + width - 1] = -float(g + 3);
    }
    {
        Gate6Stats stats(dir.string(), binding);
        CHECK(stats.start(err));
        stats.offer(sample);
    }
    auto count = [&]() {
        std::ifstream f(file, std::ios::binary);
        uint64_t n = 0;
        f.seekg(16).read(reinterpret_cast<char*>(&n), 8);
        return n;
    };
    CHECK(!fs::exists(file));  // No tiny first checkpoint, even on shutdown.
    // Seed 125 zero rows. Three accepted rows should cause a live checkpoint.
    {
        std::ofstream f(file, std::ios::binary);
        f.write("OSG6STA1", 8).write(reinterpret_cast<const char*>(&binding), 8);
        const uint64_t seed = 125;
        f.write(reinterpret_cast<const char*>(&seed), 8);
        f.seekp(24 + 8 * elements - 1).put(0);
    }
    auto replace = [&](size_t pos, auto value) {
        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        CHECK(f.seekp(pos).write(reinterpret_cast<const char*>(&value), sizeof(value)));
    };
    CHECK(count() == 125);
    {
        std::ofstream(file.string() + ".tmp.0") << "partial checkpoint";
        Gate6Stats stats(dir.string(), binding);
        CHECK(stats.start(err));
        stats.offer(sample);
        row[4][low + width - 1] = std::numeric_limits<float>::infinity();
        stats.offer(sample);  // cannot partially update any gate
        row[4][low + width - 1] = -7;
        stats.offer(sample);
        stats.offer(sample);
        for (int i = 0; i < 1000 && count() != 128; ++i) std::this_thread::sleep_for(2ms);
        CHECK(count() == 128);
        stats.offer(sample);  // flushed at shutdown
    }
    CHECK(count() == 129);
    fs::remove(file.string() + ".tmp.0");
    CHECK(fs::file_size(file) == 24 + 8 * elements);
    for (const auto& entry : fs::directory_iterator(dir)) CHECK(entry.path() == file);
    {
        std::ifstream f(file, std::ios::binary);
        char header[16];
        CHECK(f.read(header, sizeof(header)));
        CHECK(std::memcmp(header, "OSG6STA1\10\7\6\5\4\3\2\1", 16) == 0);
        std::vector<double> data(elements);
        CHECK(f.seekg(24).read(reinterpret_cast<char*>(data.data()), 8 * elements));
        for (int g = 0; g < 5; ++g) {
            const double* sums = data.data() + g * stride;
            const double* outer = sums + low;
            const double* squares = outer + matrix;
            CHECK(sums[0] == 4 * (g + 1) && sums[low - 1] == -8);
            CHECK(outer[0] == 4 * (g + 1) * (g + 1));
            CHECK(outer[low - 1] == -8 * (g + 1) && outer[(low - 1) * low] == outer[low - 1]);
            CHECK(squares[0] == 6.25 && squares[width - 1] == 4 * (g + 3) * (g + 3));
            if (g < 4) {
                const double* pair = data.data() + 5 * stride + g * matrix;
                CHECK(pair[low - 1] == -8 * (g + 1) && pair[(low - 1) * low] == -8 * (g + 2));
            }
        }
    }
    // Saturate the ring from several producers. Dropping whole samples is fine.
    {
        Gate6Stats stats(dir.string(), binding);
        CHECK(stats.start(err));
        std::thread threads[4];
        for (auto& t : threads)
            t = std::thread([&] { for (int i = 0; i < 64; ++i) stats.offer(sample); });
        for (auto& t : threads) t.join();
    }
    const auto n = count();
    CHECK(n > 129 && n <= 129 + 256);
    {
        std::ifstream f(file, std::ios::binary);
        double last = 0;
        CHECK(f.seekg(-8, std::ios::end).read(reinterpret_cast<char*>(&last), 8));
        CHECK(last == 4 * double(n - 125));
    }
    auto refused = [&](uint64_t key) {
        Gate6Stats stats(dir.string(), key);
        err.clear();
        CHECK(!stats.start(err) && !err.empty());
    };
    refused(binding + 1);
    CHECK(count() == n);
    replace(24 + 8 * (low + 1), 1.0);  // asymmetric outer product
    refused(binding);
    replace(24 + 8 * (low + 1), 0.0);
    replace(24 + 8 * (elements - 1), 1e30);  // impossible cross moment
    refused(binding);
    replace(24 + 8 * (elements - 1), std::numeric_limits<double>::quiet_NaN());
    refused(binding);
    replace(24 + 8 * (elements - 1), 4 * double(n - 125));
    std::ofstream(file, std::ios::binary | std::ios::app).put('x');
    refused(binding);
    fs::resize_file(file, 24 + 8 * elements - 1);
    refused(binding);
    fs::remove_all(dir);
    if (!failures) std::puts("gate6_stats_test: OK");
    return failures ? 1 : 0;
}
