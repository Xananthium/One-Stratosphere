// No model or CUDA runtime needed.
#include "strata/kernels/gdn_budget.hpp"

#include <chrono>
#include <fstream>
#include <limits>

namespace b = strata::kernels::gdn_budget;
namespace fs = std::filesystem;
using b::history::Read;

static void env(const char* key, const char* value) {
#ifdef _WIN32
    _putenv_s(key, value ? value : "");
#else
    if (value) setenv(key, value, 1);
    else unsetenv(key);
#endif
}

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* msg) {
        if (!ok) {
            ++failures;
            std::fprintf(stderr, "FAIL: %s\n", msg);
        }
    };
    for (auto name : {"STRATA_GDN_TOLERANCE", "STRATA_GDN_CAPACITY", "STRATA_GDN_AUDIT", "STRATA_GDN_EXPIRY"})
        env(name, nullptr);
    b::View v;
    std::string err;
    check(!b::enabled(), "opt-in only");
    check(b::settings(v, err) && v.capacity == 48 && v.tolerance == .01f && v.audit_stride == 64, "defaults");
    for (auto bad : {"0", "-1", "2.1", "nan", "inf", "1e-60", "bad", ".1tail"}) {
        env("STRATA_GDN_TOLERANCE", bad);
        check(!b::settings(v, err), "reject malformed or out-of-range tolerance");
    }
    env("STRATA_GDN_TOLERANCE", "0.02");
    for (auto bad : {"0", "49", "1.5", "-1", "2x"}) {
        env("STRATA_GDN_CAPACITY", bad);
        check(!b::settings(v, err), "reject invalid capacity");
    }
    env("STRATA_GDN_CAPACITY", "32");
    for (auto bad : {"0", "-1", "1.5", "4294967296"}) {
        env("STRATA_GDN_AUDIT", bad);
        check(!b::settings(v, err), "reject invalid stride");
    }
    env("STRATA_GDN_AUDIT", "13");
    check(b::settings(v, err) && v.tolerance == .02f && v.capacity == 32 && v.audit_stride == 13,
          "explicit limits");

    std::vector<b::Counter> counters(v.width * 2);
    v.heads = counters.data();
    check(v.offset(1).heads == v.heads + v.width && v.offset(1).first_head == unsigned(v.width),
          "global audit phase and layer offset");
    for (int h = 0; h < v.width; ++h) {
        int samples = 0;
        for (b::Count t = 0; t < 4 * v.audit_stride; ++t)
            samples += b::choose(v, h, t, 0).audit;
        check(samples == 4, "every head audited exactly once per stride");
    }
    check(b::choose(v, 0, 0, 0).audit && !b::choose(v, 1, 0, 0).audit, "stagger by head");
    check(b::next_cold(0,false) == 1 && b::next_cold(1,false) == 2, "unproductive cycles back off");
    check(b::next_cold(4,false) == 4 && b::next_cold(4,true) == 0, "bounded retry and recovery");
    auto& c = counters[v.width + 1];
    auto update = [&](float rms, int skipped = 4) { c.guard = b::next_guard(c.guard, v.tolerance, rms, skipped); };
    auto plan = [&] { return b::choose(v.offset(1), 1, c.visits, c.guard); };
    check(plan().capacity == 32 && plan().tolerance == .02f, "cold start");
    update(.015f);
    check(plan().tolerance == .01f, "near miss halves budget");
    update(0, 0);
    check(c.guard == 8, "no omission provides no evidence for loosening");
    for (int i = 0; i < 7; ++i) update(.001f);
    check(plan().tolerance == .01f, "require eight low-error audits");
    update(.001f);
    check(plan().tolerance == .02f, "qualified recovery");
    update(.03f);
    check(plan().tolerance == .005f, "excess error tightens by two levels");
    update(std::numeric_limits<float>::quiet_NaN());
    check(c.guard == b::max_guard && plan().tolerance == .0025f, "invalid label fails closed");
    for (int i = 0; i < 100; ++i) update(0);
    check(plan().tolerance == v.tolerance && !c.guard, "recovery cannot overspend");
    check(counters[1].guard == 0, "other layer unaffected");

    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("strata_gdn_budget_" + std::to_string(id));
    if (!fs::create_directory(dir)) return 1;
    const auto base = (dir / "model" / "feedback").string();
    using b::history::Profile;
    Profile gpu(base.c_str(), 0, 0, 2, v);
    Profile gpu1(base.c_str(), 1, 0, 2, v);
    Profile stage(base.c_str(), 0, 2, 2, v);
    check(gpu.path != gpu1.path && gpu.path != stage.path, "separate device and stage profiles");
    check(Profile(nullptr, 0, 0, 2, v).path.empty(), "no implicit profile path");
    std::vector<b::Counter> restored(gpu.count);
    check(gpu.read(restored.data()) == Read::Missing, "cold profile");
    c.visits = 9007199254740993ull;
    c.committed = c.visits - 1;
    c.audits = 5;
    c.misses = 2;
    update(.015f);
    auto same = [&] { return !std::memcmp(counters.data(), restored.data(), gpu.count * sizeof(c)); };
    check(gpu.write(counters.data()) && gpu.read(restored.data()) == Read::Loaded && same(),
          "restart preserves counters, rotation and guard");
#ifndef _WIN32
    const auto shared = fs::perms::group_all | fs::perms::others_all;
    check((fs::status(gpu.path).permissions() & shared) == fs::perms::none, "private file");
#endif
    ++c.audits;
    check(gpu.write(counters.data()) && gpu.read(restored.data()) == Read::Loaded && same(),
          "atomic replacement");
    auto other = strata::core::kCompiledGeometry;
    other.n_embd += 256;
    Profile incompatible(base.c_str(), 0, 0, 2, v, other);
    check(incompatible.read(restored.data()) == Read::Invalid && same(), "wrong model shape");
    auto changed = v;
    changed.tolerance *= .5f;
    check(Profile(base.c_str(), 0, 0, 2, changed).read(restored.data()) == Read::Invalid && same(),
          "wrong error ceiling");
    fs::copy_file(gpu.path, stage.path);
    check(stage.read(restored.data()) == Read::Invalid && same(), "refuse another stage with equal size");
    auto invalid = [&](const char* msg) {
        check(gpu.read(restored.data()) == Read::Invalid && same(), msg);
    };
    std::ofstream(gpu.path, std::ios::binary | std::ios::app).put('x');
    invalid("trailing garbage");
    fs::resize_file(gpu.path, 10);
    invalid("truncated profile");
    check(gpu.write(counters.data()), "replace test fixture");
    {
        std::fstream f(gpu.path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(sizeof gpu.header);
        f.put('x');
    }
    invalid("corrupt payload");
    c.guard = b::max_guard + 1;
    check(gpu.write(counters.data()), "write malformed test fixture");
    c.guard = restored[v.width + 1].guard;
    invalid("wrong guard with valid checksum");
    fs::create_directory(gpu1.path);
    check(!gpu1.write(counters.data()) && fs::is_directory(gpu1.path), "failed save preserves target");
    for (const auto& entry : fs::directory_iterator(dir / "model"))
        check(entry.path().filename().string().find(".tmp.") == std::string::npos, "temporary files cleaned");
    fs::remove_all(dir);
    if (!failures) std::puts("gdn_budget_test: OK");
    return failures ? 1 : 0;
}
