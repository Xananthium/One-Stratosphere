// mtp_batch_parity PACK MTP_RT GGUF_SHARD
// Real native weights, deterministic residuals and Q4 history. Uses one GPU,
// with no server, tokenization or target forward pass.
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/spec/acceptance_estimator.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

namespace strata::core {
struct MtpParity {
    // Called only between completed private chain steps. The sampler
    // applies penalties in place but leaves the full logits untruncated.
    static double feature(const MtpDrafter& d, float temperature) {
        std::vector<float> logits(d.dhead_ ? d.n_dvocab_ : d.n_vocab_);
        const auto e = cudaMemcpy(logits.data(), d.head_logits_, logits.size() * sizeof(float), cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
        const auto best = std::max_element(logits.begin(), logits.end());
        const double temp = temperature * spec_draft_temp_scale();
        double tail = 0;
        for (auto it = logits.begin(); it != logits.end(); ++it)
            if (it != best) tail += std::exp((double(*it) - *best) / temp);
        constexpr double cap = spec::AcceptanceFit::max_log_odds;
        return std::clamp(-std::log(tail), -cap, cap);
    }
};
}  // namespace strata::core

namespace {
using namespace strata::core;
using namespace strata::kernels;
using Request = MtpBatch::Request;
using Slots = std::vector<std::unique_ptr<MtpDrafter>>;
constexpr auto& g = kCompiledGeometry;
constexpr int context = 66048, window = 32768, max_t = 6;
constexpr int stride = g.hc_dim() * max_t;

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Buffer {
    void* data = nullptr;
    explicit Buffer(size_t bytes) { check(cudaMalloc(&data, bytes)); }
    ~Buffer() { cudaFree(data); }
};
struct State {
    QsaState kv;
    Buffer arena{qsa_state_bytes(g, context)};
    State() { require(qsa_state_init(g, context, arena.data, kv) != 0, "RoPE state"); }
    ~State() { qsa_state_release_host(kv); }
};

void compare(const MtpDrafter& a, const MtpDrafter& b, bool sampled, const std::string& label,
             const std::vector<double>& features = {}) {
    const bool adaptive = !features.empty();
    const size_t n = b.chain_count();
    require(a.chain_count() == (adaptive ? int(features.size()) : std::max(1, b.chain_count())), label + " depth");
    require(!std::memcmp(a.chain_tok(), b.chain_tok(), n * sizeof(int32_t)), label + " token");
    require(!std::memcmp(a.chain_prob(), b.chain_prob(), n * sizeof(float)), label + " confidence bits");
    for (int j = 0; j < max_t - 1; ++j) {
        const bool published = sampled && j < int(n);
        const bool oracle = adaptive ? j < int(features.size()) : published;
        require(bool(a.chain_q(j)) == oracle && bool(b.chain_q(j)) == published, label + " stale q");
        if (adaptive && !published)
            require(!b.chain_tok()[j] && !b.chain_prob()[j] && std::isnan(b.chain_features()[j]),
                    label + " stale adaptive output");
        if (!published) continue;
        int32_t x[kSpecQStride], y[kSpecQStride];
        check(cudaMemcpy(x, a.chain_q(j), sizeof(x), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y, b.chain_q(j), sizeof(y), cudaMemcpyDeviceToHost));
        require(!std::memcmp(x, y, sizeof(x)), label + " sparse q step " + std::to_string(j));
        if (adaptive)
            require(std::abs(features[j] - b.chain_features()[j]) < 2e-5,
                    label + " full-vocabulary log-odds step " + std::to_string(j));
    }
    // A full-depth oracle intentionally wrote extra cells. Compare entire
    // rings again after replay from the same prefix at matching depth.
    if (adaptive && b.chain_count() != a.chain_count()) return;
    // Compare entire rings and mirrors, including abandoned speculative
    // tails and untouched guard pages. Neither path may write a stopped lane.
    const auto& x = a.kv_state();
    const auto& y = b.kv_state();
    require(x.host_bytes == y.host_bytes && !std::memcmp(x.host_base, y.host_base, x.host_bytes),
            label + " host mirror");
    const auto s = qsa_shapes(g);
    const size_t bytes = x.n_slots * s.page_size * kv_q4_bytes_per_cell(s) / 2;
    std::vector<uint8_t> lhs(bytes), rhs(bytes);
    for (bool v : {false, true}) {
        check(cudaMemcpy(lhs.data(), v ? x.v_q4 : x.k_q4, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(rhs.data(), v ? y.v_q4 : y.k_q4, bytes, cudaMemcpyDeviceToHost));
        require(lhs == rhs, label + (v ? " V ring" : " K ring"));
    }
}

void run(const std::string& pack, const std::string& rt, const std::string& shard) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    apply_nv_defaults(prop.major, prop.minor);
    qsa_set_kv_q4(true);
    gr_set_native_mmvf(true);
    native_moe_combine_set_enabled(true);
    native_router_set_enabled(true);
    native_qsa_set_enabled(true);
    native_rope_set_enabled(true);
    shared_expert_set_native_bf16(true);
    fused_gr_check();

    // Load just the pack metadata. The head and embedding come from GGUF.
    std::string err, line;
    std::ifstream index(pack + "/index.txt");
    std::set<std::string> skip;
    while (std::getline(index, line)) {
        std::istringstream fields(line);
        std::string name;
        if (fields >> name && name.front() != '#') skip.insert(name);
    }
    WeightTable wt;
    require(wt.load(pack, nullptr, 0, err, &skip), err);
    const auto shards = strata::gguf_split_paths(shard);
    NativeHead head;
    NativeEmbed embed;
    require(head.load(shards, g.n_embd, g.n_vocab, err), err);
    require(embed.load(shards, g.n_embd, g.n_vocab, err), err);
    set_native_embed(&embed);

    State state;
    SessionState session;
    session.qsa_states = &state.kv;
    session.max_cells = context;
    Buffer residual(4 * stride * sizeof(float));
    auto* rows = static_cast<float*>(residual.data);
    std::mt19937 rng(876);
    std::vector<float> input(4 * stride);
    for (auto& x : input) x = (int(rng() % 2049) - 1024) / 1024.0f;
    check(cudaMemcpy(rows, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));

    MtpDrafter weights;
    weights.set_pipeline_sampling(true);
    require(weights.load(rt, g, session, max_t, err, window), err);
    require(weights.bind(wt, &head, rows, err), err);
    Slots reference, actual;
    SessionState slot_session[4];
    cudaEvent_t copied[4];
    for (int b = 0; b < 4; ++b) {
        slot_session[b].qsa_states = &state.kv;
        slot_session[b].max_cells = context;
        slot_session[b].mrope_base = b < 3 ? b * 31 : 0;
        check(cudaEventCreateWithFlags(&copied[b], cudaEventDisableTiming));
        check(cudaEventRecord(copied[b]));
        for (Slots* slots : {&reference, &actual}) {
            auto& d = *slots->emplace_back(std::make_unique<MtpDrafter>());
            d.set_force_capture(true);
            require(d.load(rt, g, slot_session[b], max_t, err, window, &weights, true), err);
            require(d.bind(wt, &head, rows + b * stride, err, &weights), err);
            require(d.prepare_chain(err, true), err);
            const auto& kv = d.kv_state();
            require(kv.kv_mode == 2 && kv.kv_q4 && kv.host_base, "expected a mirrored Q4 ring");
            // Distinct nonzero finite scale/code patterns expose slot mixups.
            std::memset(kv.host_base, 0x26 + b, kv.host_bytes);
        }
    }
    MtpBatch batch;
    require(batch.prepare(actual, err), err);
    require(batch.width() == 4, "the multi-slot graphs were not selected");
    const int wrap = int(actual.front()->kv_state().n_slots * qsa_shapes(g).page_size);
    int position[] = {0, 61, wrap - 4, context - 32};
    for (int b = 0; b < 4; ++b)
        for (auto* slots : {&reference, &actual}) (*slots)[b]->kv_restore(position[b]);

    // Admissions use the synchronous draft path before the first verdict.
    // A first sampled draft must have a distribution even with no prior chain.
    for (auto* slots : {&reference, &actual}) {
        auto& d = *(*slots)[0];
        d.set_draft_sampling(SamplerParams{});
        int32_t tokens[max_t]{};
        int count = 0;
        require(d.draft_first(1, rows + stride, 7, 0, tokens, err, nullptr, 1.01f, &count), err);
        require(count == 1 && d.chain_q(0) && !d.chain_q(1), "admission proposal distribution");
    }

    std::vector<int32_t> history(4101);
    for (auto& token : history) token = rng() % 100;
    int proposals = 0, sampled = 0, trimmed = 0;
    double ms[2] = {};
    for (int round = 0; round < 12; ++round) {
        // Keep every step of the first few rounds, then mix probability
        // exits, shorter request budgets, same-width replays and reversals.
        int order[] = {3, 1, 0, 2};
        std::rotate(order, order + round % 4, order + 4);
        Request requests[4]{};
        for (int t = 0; t < 4; ++t) {
            const int b = order[t];
            auto& r = requests[t];
            r.slot = actual[b].get();
            r.copied = copied[b];
            r.keep = (b + round) % 4 + 1;
            r.depth = round < 3 ? 3 : 1 + (round + t) % 3;
            // All KV, then two live chains, then one, then reuse all four.
            if (round == 8 || (round == 9 && t % 2 == 0) || (round == 10 && t != 3)) r.depth = 0;
            r.p = b == 3 && round >= 10 ? context - r.keep - std::max(0, r.depth - 1) : position[b];
            r.min_p = r.depth && round >= 3 && t == 0 ? 1.01f : 0.0f;
            position[b] += r.keep;
            for (int i = 0; i < r.keep; ++i) r.tokens[i] = rng() % g.n_vocab;
            SamplerParams sp;
            sp.greedy = round == 0 || (round != 1 && (round + b) % 3 == 0);
            sp.top_k = std::array{1, 17, 64, 0}[b];
            sp.top_p = 0.84f + b * 0.03f;
            sp.temperature = 0.85f + 0.11f * b;
            sp.seed = (uint64_t(rng()) << 32) | rng();
            sp.penalty_last_n = std::array{0, 11, 64, 4096}[b];
            sp.penalty_repeat = 1.05f;
            sp.penalty_present = 0.25f;
            sp.penalty_freq = 0.125f;
            if (round == 1 && b == 0) r.min_p = 1.0f;  // equality must continue
            for (auto* slots : {&reference, &actual}) {
                auto& d = *(*slots)[b];
                // Leave previous sampled state intact on KV-only launches. The
                // reference runs one greedy step and discards its proposal.
                if (!r.depth && slots == &actual) continue;
                if (!r.depth) sp.greedy = true;
                d.set_draft_sampling(sp);
                d.set_draft_history(history.data(), history.size(), r.tokens[r.keep - 1]);
                require(d.coupled() == !sp.greedy && !d.chain_q(0), "sampler selection and stale q");
            }
        }

        for (int k = 0; k < 2; ++k) {
            const bool grouped = (round + k) % 2;
            auto& slots = grouped ? actual : reference;
            const auto start = std::chrono::steady_clock::now();
            if (grouped) {
                const int first = round < 3 || round >= 8 ? 4 : 2 + round % 3;
                require(batch.launch(requests, first, err), err);
                // Queue a second verdict before collecting the first.
                require(batch.launch(requests + first, 4 - first, err), err);
            } else {
                for (int t = 0; t < 4; ++t) {
                    const auto& r = requests[t];
                    auto& d = *reference[order[t]];
                    check(cudaStreamWaitEvent(d.stream(), r.copied, 0));
                    require(d.chain_launch(r.keep, r.tokens, r.p, r.keep - 1, nullptr, 0,
                                           std::max(1, r.depth), 0, err, r.min_p), err);
                }
            }
            for (auto& d : slots) {
                require(d->chain_live() && !d->chain_q(0), "missing slot event or stale proposal");
                require(d->idle(err), err);
                require(d->chain_poll(err) == 1, "missing stream join: " + err);
            }
            if (round == 1 || round == 2)
                ms[grouped] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        for (int t = 0; t < 4; ++t) {
            const int b = order[t];
            const auto& d = *actual[b];
            const auto& r = requests[t];
            const std::string label = "round " + std::to_string(round) + ", slot " + std::to_string(b);
            compare(*reference[b], d, d.coupled(), label);
            require(d.chain_count() == (r.min_p > 1.0f ? 1 : r.depth), label + " stop");
            proposals += d.chain_count();
            sampled += d.coupled() ? d.chain_count() : 0;
            trimmed += r.depth - d.chain_count();
        }
    }
    require(batch.tiles() == 12 && batch.batched_chains() == 36 && batch.singletons() == 3,
            "unexpected grouped launch counts");
    Request invalid[2]{};
    for (int b = 0; b < 2; ++b) {
        invalid[b].slot = actual[b].get();
        invalid[b].copied = copied[b];
        invalid[b].keep = 1;
        invalid[b].depth = 2;
    }
    invalid[1].p = context - 1;
    require(!batch.launch(invalid, 2, err) && !actual[0]->chain_live(), "invalid context was queued");
    invalid[0].depth = invalid[1].depth = 0;
    invalid[1].p = context;
    require(!batch.launch(invalid, 2, err) && !actual[0]->chain_live(), "invalid KV update was queued");

    // Replay the same prefix beyond the physical ring. Slot 3 alternates
    // between its private IF graph and the shared WHILE graph. Bias +2
    // gives p in [.86, .92], -2 gives [.10, .17] for the full draft head.
    // With two slots and budget two, the high row beats the low row's
    // survival at step one. After two steps it owns both top survivals.
    const struct {
        int width, quota;
        float stop, lead_bias;
        int expected;
        bool restore;
        int depth = 3;
        float row_price = 0;
    } replays[] = {
        {1, 3, .04f, 2, 3, true}, {2, 1, .23f, 2, 2, false},
        {1, 3, .04f, -2, 1, true},  // low fit after earlier high survival at position two
        {1, 3, .04f, 2, 3, false}, {4, 3, .40f, 2, 1, false},
        {1, 0, 0, 2, 1, false}, {4, 3, 0, 2, 3, false},
        {1, 5, .04f, 2, 5, true, 5}, {1, 5, .04f, 2, 1, false, 5, .85f},
        {4, 5, .06f, 2, 1, false, 5, .85f}, {4, 5, 0, 2, 5, false, 5},
    };
    constexpr int prefix = context - 256;
    constexpr int order[] = {3, 0, 2, 1};
    int adaptive_chains = 0, adaptive_proposals = 0;
    for (const auto& replay : replays) {
        Request requests[4]{};
        strata::spec::AcceptanceFit fits[4];
        std::vector<double> features[4];
        if (replay.restore)
            for (auto* slots : {&reference, &actual})
                for (auto& d : *slots) d->kv_restore(prefix);
        for (int t = 0; t < replay.width; ++t) {
            const int b = order[t];
            auto& r = requests[t];
            r.slot = actual[b].get();
            r.copied = copied[b];
            r.keep = b + 1;
            r.p = prefix;
            r.depth = replay.depth;
            r.min_p = 1.01f;  // an active fit supersedes the legacy gate
            fits[t].slope = .01f;
            for (float& bias : fits[t].bias) bias = t == 0 ? replay.lead_bias : -2.f;
            r.fit = &fits[t];
            r.draft_budget = replay.quota;
            r.draft_stop = replay.stop;
            r.row_price = replay.row_price;
            for (int i = 0; i < r.keep; ++i) r.tokens[i] = rng() % g.n_vocab;
            SamplerParams sp;
            sp.seed = (uint64_t(rng()) << 32) | rng();
            sp.top_k = std::array{17, 1, 32, 64}[b];
            sp.top_p = .97f;
            sp.temperature = .9f;
            sp.penalty_last_n = 4096;
            sp.penalty_repeat = 1.05f;
            for (auto* slots : {&reference, &actual}) {
                auto& d = *(*slots)[b];
                d.set_draft_sampling(sp);
                d.set_draft_history(history.data(), history.size(), r.tokens[r.keep - 1]);
                require(d.coupled() && !d.chain_q(0), "adaptive sampler reuse");
            }
            auto& full = *reference[b];
            check(cudaStreamWaitEvent(full.stream(), r.copied, 0));
            require(full.chain_launch(r.keep, r.tokens, r.p, r.keep - 1, nullptr, 0, 1, 1, err), err);
            for (int j = 0; j < r.depth; ++j) {
                if (j) require(full.chain_extend(j + 1, err), err);
                require(full.chain_live() && !full.chain_q(0), "reference in-flight q");
                require(full.idle(err) && full.chain_poll(err) == 1, "reference stream join " + err);
                features[t].push_back(MtpParity::feature(full, sp.temperature));
            }
        }
        require(batch.launch(requests, replay.width, err), err);
        for (int t = 0; t < replay.width; ++t) {
            const int b = order[t];
            const auto label = "adaptive chain " + std::to_string(++adaptive_chains) + ", slot " + std::to_string(b);
            auto& d = *actual[b];
            require(d.chain_live() && !d.chain_q(0), label + " in-flight q");
            require(d.idle(err) && d.chain_poll(err) == 1, label + " stream join " + err);
            require(d.chain_count() == replay.expected, label + " adaptive stop");
            compare(*reference[b], d, true, label, features[t]);
            adaptive_proposals += d.chain_count();
        }
    }
    for (auto e : copied) check(cudaEventDestroy(e));
    set_native_embed(nullptr);
    std::printf("mtp_batch_parity: PASS 39 chains, 9 KV only, %d proposals, %d sampled, %d trimmed, ring wrap %d. "
                "Two 4x3 windows, wall ms total: private %.3f, batched %.3f. "
                "Adaptive caps 3 and 5: %d chains, %d proposals at position %d\n", proposals, sampled, trimmed,
                wrap, ms[0], ms[1], adaptive_chains, adaptive_proposals, prefix);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: mtp_batch_parity PACK MTP_RT GGUF_SHARD\n");
        return 2;
    }
    try {
        run(argv[1], argv[2], argv[3]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "mtp_batch_parity: %s\n", e.what());
        return 1;
    }
}
