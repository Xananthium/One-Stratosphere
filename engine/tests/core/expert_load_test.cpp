// Exercise the host reader without a model or a GPU. Layer boundaries,
// scatter strides and read sizes deliberately disagree.
#include "strata/core/pinned.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace strata::core;

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("strata-expert-load-" + std::to_string(stamp));
    if (!fs::create_directory(dir)) return 1;
    const auto file = dir / "experts.bin";
    const std::vector<uint64_t> off{0, 85, 217}, len{85, 132, 126};
    const PadMap padded{{0, 160, 352}, {17, 22, 21}, {32, 32, 32}, 544};
    std::vector<uint8_t> src(343);
    for (size_t i = 0; i < src.size(); ++i) src[i] = uint8_t(i * 73 + 11);
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(src.data()), src.size());
    const std::atomic<int> ready{4};
    auto check = [](bool ok) { if (!ok) throw std::runtime_error("expert load mismatch"); };
    for (bool scatter : {false, true}) {
        std::vector<uint8_t> expected(padded.total + 1, 0xa5);
        std::vector<uint64_t> sums;
        for (size_t i = 0; i < len.size(); ++i) {
            sums.push_back(fnv1a64(src.data() + off[i], len[i]));
            for (uint64_t j = 0; j < len[i]; ++j) {
                const auto dst = scatter ? padded.blob_off(i, j / padded.blob[i]) + j % padded.blob[i] : off[i] + j;
                expected[dst] = src[off[i] + j];
            }
        }
        for (bool inspect : {false, true}) {
            std::vector<uint8_t> dst(expected.size(), 0xa5);
            const auto st = load_experts_ranges(file.string(), dst.data(), off, len, 3, 43, &ready,
                                                scatter ? &padded : nullptr, false, inspect);
            check(st.ok && st.layers == len.size() && st.bytes == src.size() && dst == expected);
            check(inspect ? st.layer_checksums == sums : st.layer_checksums.empty());
        }
        if (!scatter) {
            std::vector<uint8_t> dst(src.size());
            const auto st = load_experts_ranges(file.string(), dst.data(), off, len, 1, 16);
            check(st.ok && st.layer_checksums == sums && dst == src);
        }
    }
    fs::resize_file(file, src.size() - 1);
    for (bool scatter : {false, true}) {
        std::vector<uint8_t> dst(padded.total);
        const auto st = load_experts_ranges(file.string(), dst.data(), off, len, 2, 43, nullptr,
                                            scatter ? &padded : nullptr, false, false);
        check(!st.ok && st.error.find("short read in layer 2") != std::string::npos);
    }
    fs::remove(file);
    fs::remove(dir);
}
