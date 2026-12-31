// Learned QSA counters across restarts. No GPU or model required.
#include "strata/kernels/qsa_learned_profile.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;
namespace tp = strata::kernels::two_pass;
using tp::ProfileRead;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", what);
            ++failures;
        }
    };
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("strata_qsa_profile_" + std::to_string(id));
    if (!fs::create_directory(dir)) return 1;
    const auto base = (dir / "model" / "learned.bin").string();
    const auto gpu0 = tp::profile_path(base, 0), gpu1 = tp::profile_path(base, 1);
    check(gpu0 == base + ".gpu0" && gpu1 == base + ".gpu1", "distinct device paths");
    check(tp::profile_path("", 0).empty() && tp::profile_path(base, -1).empty(), "no unintended default path");

    using Counters = std::array<unsigned long long, 4>;
    const Counters first{0, 1, 9007199254740993ULL, ~0ULL}, next{12, 13, 14, 15};
    Counters out = next;
    auto read = [&](const std::string& path) { return tp::read_profile(path, out.data(), out.size()); };
    auto save = [](const std::string& path, const Counters& v) { return tp::write_profile(path, v.data(), v.size()); };
    check(read(gpu0) == ProfileRead::Missing && out == next, "missing profile leaves counters unchanged");
    check(save(gpu0, first) && read(gpu0) == ProfileRead::Loaded && out == first, "64-bit round trip");
    check(read(gpu1) == ProfileRead::Missing && save(gpu1, first), "independent device");

    const fs::path history = gpu0 + ".history";
    fs::path daily;
    if (fs::is_directory(history))
        for (const auto& file : fs::directory_iterator(history)) daily = file.path();
    check(daily.extension() == ".bin" && !fs::equivalent(gpu0, daily), "independent daily binary snapshot");
    check(save(gpu0, next) && read(gpu0) == ProfileRead::Loaded && out == next, "replace on second save");
    check(read(daily.string()) == ProfileRead::Loaded && out == first, "daily snapshot retains first save");
    check(read(gpu1) == ProfileRead::Loaded && out == first, "other device retained its counters");

    check(!tp::write_profile(gpu0, nullptr, first.size()) && !tp::write_profile(gpu0, first.data(), 0),
          "bad save arguments refused");
    check(read(gpu0) == ProfileRead::Loaded && out == next, "refused save preserves prior file");
    check(tp::read_profile(gpu0, out.data(), out.size() - 1) == ProfileRead::Invalid && out == next,
          "incompatible layout leaves counters unchanged");
    const auto blocked = dir / "blocked";
    fs::create_directory(blocked);
    check(!save(blocked.string(), next) && fs::is_directory(blocked), "failed rename leaves target untouched");
    for (const auto& entry : fs::directory_iterator(dir))
        check(entry.path().filename().string().find(".tmp.") == std::string::npos, "failed save removes temporary");

    const auto broken = (dir / "broken.bin").string();
    auto invalid = [&](const char* what) {
        out = first;
        check(read(broken) == ProfileRead::Invalid && out == first, what);
    };
    fs::copy_file(gpu0, broken);
    for (int offset : {0, 4, 8, 12}) {
        std::fstream f(broken, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(offset);
        const auto byte = f.get();
        f.seekp(offset);
        f.put(static_cast<char>(byte ^ 1));
        f.close();
        invalid("wrong magic, version, counter count or damaged payload");
        fs::copy_file(gpu0, broken, fs::copy_options::overwrite_existing);
    }
    std::ofstream(broken, std::ios::binary | std::ios::app).put('!');
    invalid("trailing data");
    fs::resize_file(broken, fs::file_size(gpu0) - 1);
    invalid("truncated profile");
    fs::resize_file(broken, 5);
    invalid("truncated header");
    fs::remove_all(dir);
    if (!failures) std::puts("qsa_learned_profile_test: OK");
    return failures ? 1 : 0;
}
