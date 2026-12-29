// Host-only validation fixtures. CUDA is linked but must never be initialized:
// invalid restores must return before the first CUDA call or destination write.
#include "strata/core/conversation_snapshot.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <cstring>

#if defined(CONVERSATION_TEST_TRANSFERS)
// GNU/ELF link wrapping exercises the actual restore control flow without
// initializing CUDA or deliberately poisoning a real device context. This is
// host-backend fault injection, not a claim of hardware-failure recovery.
namespace {
int copy_calls = 0, sync_calls = 0, fail_copy = 0, fail_sync = 0;
size_t copied_bytes = 0;
}
extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (++copy_calls == fail_copy) return cudaErrorInvalidValue;
    copied_bytes += n;
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
// the snapshot/checkpoint copies go through a private non-blocking stream (conversation_copy.hpp)
extern "C" cudaError_t __wrap_cudaGetDevice(int* dev) { *dev = 0; return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) {
    *s = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(1)); return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    return __wrap_cudaMemcpy(dst, src, n, cudaMemcpyDefault);
}
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
extern "C" cudaError_t __wrap_cudaMemcpyBatchAsync(void* const* dst, const void* const* src, const size_t* sizes, size_t n,
                                                   cudaMemcpyAttributes*, size_t*, size_t, cudaStream_t) {
    for (size_t i = 0; i < n; ++i) {
        auto status = __wrap_cudaMemcpy(dst[i], src[i], sizes[i], cudaMemcpyDefault);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}
#endif
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() {
    return ++sync_calls == fail_sync ? cudaErrorUnknown : cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
#endif

using namespace strata::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
struct Pools {
    QsaState st;
    std::array<std::vector<uint8_t>, 8> data;
    Pools(const ModelGeometry& g, int format, size_t cells = 96) {
        st.max_cells = cells; st.n_pages = st.n_slots = cells / 4; st.idx_pooled_rows = cells / 4 + 2;
        st.kv_int8 = format == 1; st.kv_q4 = format == 2;
        const size_t per = format == 2 ? strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                      : g.head_dim * (format == 1 ? 1 : 2);
        data[0].resize(cells * g.n_head_kv * per, 0xa5); data[1] = data[0];
        data[2].resize(format == 1 ? cells * g.n_head_kv * (g.head_dim / 64) * 2 : 0, 0xa5); data[3] = data[2];
        data[4].resize(st.idx_pooled_rows * g.idx_key_dim * 4, 0xa5);
        data[5].resize(3 * g.idx_key_dim * 4, 0xa5);
        data[6].resize(g.idx_key_dim * 4, 0xa5); data[7].resize(4, 0xa5);
        if (format == 2) { st.k_q4 = data[0].data(); st.v_q4 = data[1].data(); }
        else if (format == 1) {
            st.k_q = (int8_t*) data[0].data(); st.v_q = (int8_t*) data[1].data();
            st.k_scale = (uint16_t*) data[2].data(); st.v_scale = (uint16_t*) data[3].data();
        } else { st.k_pool = (uint16_t*) data[0].data(); st.v_pool = (uint16_t*) data[1].data(); }
        st.idx_pooled = (float*) data[4].data(); st.idx_tail = (float*) data[5].data();
        st.idx_dead = (float*) data[6].data(); st.idx_block_pos = (int32_t*) data[7].data();
    }
    ConversationKv image(const ModelGeometry& g, bool index, int tokens = 9) const {
        ConversationKv k;
        k.format = qsa_kv_format(st); k.cells = (tokens + 3) / 4 * 4; k.page_size = 4;
        k.heads = g.n_head_kv; k.head_dim = g.head_dim; k.idx_dim = g.idx_key_dim;
        k.pooled_rows = index ? tokens / 4 + 1 : 0;
        k.k.resize(data[0].size() / st.max_cells * k.cells, 13); k.v = k.k;
        k.k_scale.resize(data[2].size() / st.max_cells * k.cells, 13); k.v_scale = k.k_scale;
        k.pooled.resize(k.pooled_rows * g.idx_key_dim * 4, 13);
        return k;
    }
};

void fixture(int format, int experts, bool zero_qsa, bool ple) {
    ModelGeometry g;
    g.n_layers = zero_qsa ? 3 : 8; g.n_expert = experts;
    g.ssm_state_size = 2; g.ssm_v_heads = 2; g.ssm_conv_channels = 8;
    g.n_head_kv = 1; g.head_dim = 64; g.idx_key_dim = 8;
    std::string error;
    ConversationStateSizes z;
    check(conversation_state_sizes(g, z, error), "checked canonical/pruned/zero-QSA sizing");
    Pools first(g, format), last(g, format), draft(g, format);
    std::array<QsaState, 2> layers{first.st, last.st};
    ConversationBytes gdn(z.gdn, 0xa5), history(ple ? z.ple : 0, 0xa5);
    SessionState ss;
    ss.max_cells = 96; ss.gdn_state = (float*) gdn.data();
    // the whole-model carve, as session_init leaves a one-GPU session
    ss.layer_hi = g.n_layers; ss.gdn_alloc = g.n_gdn_layers(); ss.qsa_alloc = g.n_qsa_layers();
    ss.ple_hist = ple ? (float*) history.data() : nullptr;
    ss.qsa_states = zero_qsa ? nullptr : layers.data();
    SavedConversation image;
    image.geometry = {g.n_embd,g.n_layers,g.qsa_interval,g.ssm_state_size,g.ssm_k_heads,g.ssm_v_heads,
                      g.ssm_d_conv,g.ssm_conv_channels,g.ssm_value_dim,g.n_head,g.n_head_kv,g.head_dim,
                      g.idx_q_heads,g.idx_key_dim,g.hc,g.hc_lr,g.n_expert,g.n_ff};
    image.layer_hi = g.n_layers;
    auto checkpoint = [&](size_t tokens) {
        ConversationCheckpoint c;
        c.ids.resize(tokens);
        for (size_t i = 0; i < tokens; ++i) c.ids[i] = (int32_t) i + 1;
        c.imgs = {{1, 44}};
        c.gdn.resize(z.gdn, 13); c.ple.resize(ple ? z.ple : 0, 13);
        c.tails.resize(g.n_qsa_layers() * z.tail, 13); c.dead.resize(g.n_qsa_layers() * z.dead, 13);
        c.block_pos.resize(g.n_qsa_layers() * z.block_pos, 13);
        return c;
    };
    image.live = checkpoint(9); image.checkpoints.push_back(checkpoint(5));
    image.kv.reserve((size_t) g.n_qsa_layers() + 1);
    if (!zero_qsa) { image.kv.push_back(first.image(g, true)); image.kv.push_back(last.image(g, true)); }
    image.kv.push_back(draft.image(g, false));
    check(conversation_snapshot_validate(image, ss, g, draft.st, error), "complete image validates without CUDA");
    size_t estimate = 0;
    check(conversation_snapshot_bytes({image.live.ids,image.live.imgs,image.checkpoints,true},ss,g,draft.st,estimate,error),
          "capture estimate works without CUDA");
    check(estimate == image.bytes(), "estimate covers checkpoint/indexer/spare payloads");
    auto unchanged = [&] {
        auto pristine = [](const auto& bytes) { return std::all_of(bytes.begin(),bytes.end(),[](uint8_t b){return b==0xa5;}); };
        if (!pristine(gdn) || !pristine(history) || ss.ple_prev[0] != -1 || ss.ple_prev[1] != -1) return false;
        for (const auto* p : {&first,&last,&draft}) for (const auto& bytes : p->data) if (!pristine(bytes)) return false;
        return true;
    };
    auto reject = [&](const std::function<void(SavedConversation&)>& mutate, const char* label) {
        auto bad = image; mutate(bad);
        check(conversation_snapshot_restore(bad,ss,g,draft.st,error) == ConversationRestore::invalid,label);
        check(unchanged(), "invalid restore did not touch any layer or running-state buffer");
    };
    reject([](auto& s){s.kv.back().k.pop_back();}, "late draft corruption rejected before first layer write");
    reject([](auto& s){s.geometry[16] = 128;}, "different expert geometry rejected");
    reject([](auto& s){s.live.stage_parts.emplace_back();}, "layer-split live state rejected before writes");
    reject([](auto& s){s.checkpoints[0].stage_parts.emplace_back();}, "layer-split checkpoint rejected before writes");
    reject([](auto& s){s.kv.pop_back();}, "missing KV layer rejected");
    reject([](auto& s){s.live.gdn.pop_back();}, "bad live recurrence rejected");
    reject([](auto& s){s.checkpoints.back().gdn.pop_back();}, "bad retained checkpoint rejected");
    reject([](auto& s){s.checkpoints.back().ids[0] = 99;}, "foreign checkpoint prefix rejected");
    reject([](auto& s){s.checkpoints.back().imgs[0].hash++;}, "foreign checkpoint image rejected");
    reject([](auto& s){s.live.imgs[0].start = -1;}, "negative image position rejected");
    reject([](auto& s){s.live.ids[0] = -1;}, "negative live token rejected");
    reject([](auto& s){s.live.ple.push_back(0);}, "PLE size/enabled mismatch rejected");
    reject([](auto& s){s.live.tails.push_back(0);}, "tail size/zero-QSA mismatch rejected");
    if (!zero_qsa) {
        reject([](auto& s){s.kv[1].pooled.pop_back();}, "late indexer spare row corruption rejected");
        reject([](auto& s){s.live.dead.pop_back();}, "missing indexer spare key rejected");
        reject([](auto& s){s.live.block_pos.pop_back();}, "missing indexer metadata rejected");
        ss.qsa_states = nullptr;
        check(!conversation_snapshot_validate(image,ss,g,draft.st,error), "missing QSA targets rejected");
        ss.qsa_states = layers.data();
        reject([](auto& s){s.layer_lo = 4;}, "snapshot from another layer range rejected");
        // #216's carve: a split stage owning layers [4, 8) holds GDN rows 3..5 and QSA ordinal 1 only
        SessionState stage = ss;
        stage.layer_lo = 4; stage.gdn_alloc = 3; stage.qsa_ord0 = 1; stage.qsa_alloc = 1;
        ConversationStateSizes zs;
        check(conversation_session_sizes(g,stage,zs,error) && zs.gdn == z.gdn / 6 * 3 && zs.tail == z.tail,
              "carved session sizes cover the owned rows only");
        check(!conversation_checkpoint_validate(image.live,stage,g,error), "whole-model checkpoint rejected by a carve");
        ConversationCheckpoint part = image.live;
        part.gdn.resize(zs.gdn); part.tails.resize(zs.tail); part.dead.resize(zs.dead);
        part.block_pos.resize(zs.block_pos);
        check(conversation_checkpoint_validate(part,stage,g,error), "carve-sized checkpoint validates");
        check(!conversation_snapshot_validate(image,stage,g,draft.st,error), "whole-model snapshot rejected by a carve");
        stage.qsa_alloc = 2;
        check(!conversation_session_sizes(g,stage,zs,error), "carve past the last QSA ordinal rejected");
        stage.qsa_alloc = 1; stage.gdn_alloc = 7;
        check(!conversation_session_sizes(g,stage,zs,error), "carve past the GDN rows rejected");
    }
    if (!zero_qsa) {
        // A 9-token split parked with a checkpoint at 5. The receiving slots have only two pages
        // available (8 cells), while a full restore would write a third page.
        auto target = layers;
        SessionState dst[2] = {ss, ss};
        SavedConversation donor;
        donor.stage_images.resize(1);
        auto& later = donor.stage_images[0];
        for (int k = 0; k < 2; ++k) {
            target[k].n_pages = target[k].n_slots = 2;
            dst[k].qsa_states = target.data();
            dst[k].layer_lo = k * 4; dst[k].layer_hi = k * 4 + 4;
            dst[k].qsa_ord0 = k; dst[k].qsa_alloc = 1; dst[k].gdn_alloc = 3;
            dst[k].gdn_state = (float*) (gdn.data() + k * z.gdn / 2);
            auto& part = k ? later : donor;
            part.geometry = image.geometry;
            part.layer_lo = dst[k].layer_lo; part.layer_hi = dst[k].layer_hi;
            part.kv.push_back(image.kv[k]);
            part.live = image.live;
            part.checkpoints = image.checkpoints;
            for (auto* c : {&part.live, &part.checkpoints[0]}) {
                c->gdn.resize(z.gdn / 2); c->tails.resize(z.tail);
                c->dead.resize(z.dead); c->block_pos.resize(z.block_pos);
            }
            part.checkpoints[0].gdn.assign(z.gdn / 2, 20 + k);
            part.checkpoints[0].dead.assign(z.dead, 30 + k);
        }
        later.kv.push_back(image.kv.back());
        const auto* match = &donor.checkpoints[0];
        auto valid = [&](int64_t n, const ConversationCheckpoint* c, size_t k, const QsaState* d) {
            return conversation_snapshot_validate_stage_prefix(donor, n, c, k, dst[k == 1 ? 1 : 0], g, d, error);
        };
        check(valid(5,match,0,nullptr) && valid(5,match,1,&draft.st), "split checkpoint fits prefix pages");
        check(!valid(9,nullptr,0,nullptr) && !valid(9,nullptr,1,&draft.st), "full restore requires all three pages");
        check(!valid(0,match,0,nullptr) && !valid(10,match,0,nullptr) && !valid(5,match,2,nullptr),
              "stage and prefix bounds checked");
        check(!valid(5,nullptr,0,nullptr) && !valid(6,match,0,nullptr) && !valid(5,&image.checkpoints[0],0,nullptr),
              "exact checkpoint required from the donor");
        check(!valid(5,match,0,&draft.st) && !valid(5,match,1,nullptr), "draft ownership checked on both stages");
        target[1].n_pages = 1;
        check(!valid(5,match,1,&draft.st), "shorter than rounded prefix rejected");
        target[1].n_pages = 2;
        later.checkpoints[0].imgs[0].hash++;
        check(!valid(5,match,1,&draft.st), "misaligned checkpoint image identity rejected");
        later.checkpoints[0].imgs[0].hash--;
        later.kv.back().k.pop_back();
        check(conversation_snapshot_restore_stage_prefix(donor,5,match,1,dst[1],g,&draft.st,error)
                  == ConversationRestore::invalid && unchanged(), "even unused draft suffix must be intact before writes");
        later.kv.back() = image.kv.back();
#if defined(CONVERSATION_TEST_TRANSFERS)
        copy_calls = sync_calls = fail_copy = fail_sync = 0;
        check(conversation_snapshot_restore_stage_prefix(donor,5,match,0,dst[0],g,nullptr,error)
                  == ConversationRestore::restored &&
              conversation_snapshot_restore_stage_prefix(donor,5,match,1,dst[1],g,&draft.st,error)
                  == ConversationRestore::restored, "split restore writes both stages directly");
        for (const auto* p : {&first, &last, &draft}) {
            for (size_t i = 0; i < 4; ++i) {
                const auto& bytes = p->data[i];
                const auto cut = bytes.begin() + bytes.size() * 8 / 96;
                check(std::all_of(bytes.begin(), cut, [](uint8_t x) { return x == 13; }) &&
                      std::all_of(cut, bytes.end(), [](uint8_t x) { return x == 0xa5; }),
                      "K/V and scale writes stop at the rounded checkpoint, including the draft");
            }
        }
        for (int k = 0; k < 2; ++k) {
            const auto& pooled = (k ? last : first).data[4];
            check(gdn[k * z.gdn / 2] == 20 + k && pooled[z.dead] == 30 + k && pooled[2 * z.dead] == 0xa5 &&
                  dst[k].ple_prev[0] == 4 && dst[k].ple_prev[1] == 5,
                  "checkpoint recurrence and spare row override the longer live state on each stage");
        }
        target[0].n_pages = target[0].n_slots = 3;
        check(conversation_snapshot_restore_stage_prefix(donor,9,nullptr,0,dst[0],g,nullptr,error)
                  == ConversationRestore::restored && gdn[0] == 13 && dst[0].ple_prev[1] == 9,
              "live endpoint restore uses the live recurrent state");
        fail_copy = copy_calls + 2;
        check(conversation_snapshot_restore_stage_prefix(donor,5,match,1,dst[1],g,&draft.st,error)
                  == ConversationRestore::transfer_failed, "partial stage write is fatal");
#endif
    }
    if (!zero_qsa) {
        // A slot holds the full donor at lookup. After parking the outgoing
        // turn, the scheduler trims to the new prompt before the actual copy.
        constexpr int width = SlotBlockPool::cells, captured = 2 * width + 3;
        Pools a(g, format, 3 * width), b(g, format, 3 * width), d(g, format, 3 * width);
        std::array<QsaState, 2> target{a.st, b.st};
        SessionState dst = ss;
        dst.qsa_states = target.data();
        dst.max_cells = a.st.max_cells;
        SlotBlockPool::Layout stride{};
        for (size_t i = 0; i < 4; ++i) stride[i] = a.data[i].size() / 3;
        stride[4] = SlotBlockPool::pages * z.dead;
        SlotBlockPool pool(3, stride);
        SlotBlockTable table(pool, 0, dst.max_cells);
        for (auto& layer : target) layer.blocks = &table;
        auto saved = image;
        saved.live = checkpoint(captured);
        saved.checkpoints = {checkpoint(width - 1), checkpoint(width), checkpoint(width + 13)};
        saved.kv = {a.image(g, true, captured), b.image(g, true, captured), d.image(g, false, captured)};
        auto valid = [&](size_t i) {
            const auto& c = saved.checkpoints[i];
            return conversation_snapshot_validate_stage_prefix(saved, c.ids.size(), &c, 0, dst, g, &d.st, error);
        };
        check(table.grow(captured) && valid(0), "paged restore preflight with outgoing history mapped");
        table.shrink(width - 1);
        const bool fits = valid(0);
        if (!fits) std::fprintf(stderr, "trimmed restore: %s\n", error.c_str());
        check(fits, "a matched prefix fits even when all later checkpoints are unmapped");
        check(!valid(1) && !conversation_snapshot_validate(saved, dst, g, d.st, error),
              "exact block boundary needs the spare key and full restore still requires full backing");
        saved.checkpoints.back().dead.pop_back();
        check(!valid(0), "an unused checkpoint payload is still validated");
        saved.checkpoints.back().dead.push_back(13);
        saved.live.gdn.pop_back();
        check(!valid(0), "an unused live state is still validated");
        saved.live.gdn.resize(z.gdn, 13);
        check(table.grow(width) && valid(1), "one extra block supplies the boundary key");
#if defined(CONVERSATION_TEST_TRANSFERS)
        fail_copy = fail_sync = copy_calls = sync_calls = 0;
        const auto& c = saved.checkpoints[1];
        check(conversation_snapshot_restore_stage_prefix(saved, width, &c, 0, dst, g, &d.st, error) ==
                  ConversationRestore::restored, "actual restore after trimming a larger paged slot");
        for (const auto* plane : {&a, &b, &d})
            check(plane->data[0][stride[0]-1] == 13 && plane->data[0][stride[0]] == 0xa5,
                  "target and draft transfers stop at the matching boundary");
        check(a.data[4][stride[4]] == 13 && a.data[4][stride[4]+z.dead] == 0xa5,
              "the boundary has a spare index row and no writes after that row");
        // The local hit covers one target block. GDN and draft state must
        // still reach the exact checkpoint inside the next block.
        a.data[0][0] = d.data[0][0] = 77;
        auto& tail = saved.checkpoints.back();
        tail.gdn.assign(z.gdn, 31);
        check(conversation_snapshot_restore_stage_prefix(saved, tail.ids.size(), &tail, 0, dst, g, &d.st, error, width)
                  == ConversationRestore::restored && a.data[0][0] == 77 && d.data[0][0] == 13 &&
                  a.data[0][stride[0]] == 13 && gdn[0] == 31 && dst.ple_prev[1] == width + 13,
              "load only fresh target blocks and restore the exact recurrent and draft state");
#endif
    }
    auto bad_geometry = g; bad_geometry.ssm_state_size = std::numeric_limits<int64_t>::max();
    check(!conversation_state_sizes(bad_geometry,z,error), "running-state arithmetic overflow rejected");
    bad_geometry = g; bad_geometry.qsa_interval = 0;
    check(!conversation_state_sizes(bad_geometry,z,error), "zero layer interval rejected before division");
    bad_geometry = g; bad_geometry.n_head_kv = std::numeric_limits<int64_t>::max();
    check(conversation_kv_bytes(draft.st,bad_geometry,9,false)==0, "KV byte overflow rejected");
#if defined(CONVERSATION_TEST_TRANSFERS)
    auto reset = [&] {
        for (auto* p : {&first,&last,&draft}) for (auto& bytes : p->data) std::fill(bytes.begin(),bytes.end(),0xa5);
        std::fill(gdn.begin(),gdn.end(),0xa5); std::fill(history.begin(),history.end(),0xa5);
        ss.ple_prev[0] = ss.ple_prev[1] = -1;
        copy_calls = sync_calls = fail_copy = fail_sync = 0;
    };
    reset(); fail_sync = 1;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "pre-transfer CUDA synchronization failure is fatal");
    check(copy_calls==0 && unchanged(), "pre-sync failure did not mutate state");
    reset(); fail_copy = 1;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "first CUDA transfer failure is fatal");
    check(unchanged(), "first-copy failure did not mutate state");
    reset(); fail_copy = 2;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "partial CUDA transfer failure is fatal, not an invalid-image fallback");
    check(!unchanged(), "fault fixture genuinely produced partial state");
    reset(); fail_sync = 2;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "post-transfer CUDA synchronization failure is fatal");
    check(copy_calls>0 && !unchanged(), "post-sync failure occurred after state writes");
    reset();
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::restored,
          "injected host transfer backend completes a valid restore");
    check(gdn==image.live.gdn && history==image.live.ple && ss.ple_prev[0]==8 && ss.ple_prev[1]==9,
          "successful restore publishes correct running state and PLE window");
    uint64_t fingerprint = 0;
    check(conversation_kv_verify(image.kv.back(),draft.st,g,9,false,fingerprint,error), "read-back verifies complete draft payload");
    draft.data[0][0] ^= 1;
    check(!conversation_kv_verify(image.kv.back(),draft.st,g,9,false,fingerprint,error), "read-back detects corrupted draft byte");
    draft.data[0][0] ^= 1;
    fail_copy = copy_calls + 1;
    check(!conversation_kv_verify(image.kv.back(),draft.st,g,9,false,fingerprint,error), "read-back transfer failure is not a successful fingerprint");
    reset(); copied_bytes = 0;
    const ConversationView view{image.live.ids,image.live.imgs,image.checkpoints,true};
    SavedConversation full,incremental;
    check(conversation_snapshot_save(full,view,ss,g,draft.st,error), "full capture through host transfer backend");
    const size_t full_copies = copied_bytes;
    ConversationKvReuse reuse{full.kv,9,9};
    size_t peak = 0, reused = 0;
    check(conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.st,peak,error), "incremental capture admission without transfers");
    copied_bytes = 0;
    const bool saved_incrementally = conversation_snapshot_save(incremental,view,ss,g,draft.st,error,std::move(reuse),&reused);
    if (!saved_incrementally) std::fprintf(stderr,"capture error: %s\n",error.c_str());
    check(saved_incrementally, "incremental capture through host backend");
    check(reused > 0 && copied_bytes + reused == full_copies, "reused byte count measures transfers actually omitted");
    check(incremental.bytes() <= peak && incremental.live.gdn == full.live.gdn, "running state refreshed within admitted allocation");
    for (size_t i=0;i<full.kv.size();++i)
        check(incremental.kv[i].k==full.kv[i].k && incremental.kv[i].v==full.kv[i].v &&
              incremental.kv[i].k_scale==full.kv[i].k_scale && incremental.kv[i].v_scale==full.kv[i].v_scale &&
              incremental.kv[i].pooled==full.kv[i].pooled, "incremental and full capture agree across every payload");
    {
        QsaState unloaded;
        SavedConversation meta, without_draft;
        std::vector<SessionKvSource> sources;
        check(!conversation_snapshot_sources(meta,sources,view,ss,g,unloaded,error) &&
              error == "conversation snapshot: invalid K/V extent", "an explicitly supplied empty drafter remains invalid");
        // #4384 (the part kept): a K/V byte estimate that fails says which part and why, instead of a bare "invalid or
        // overflowing K/V byte estimate" - here the draft part, an empty drafter
        size_t empty_estimate = 0;
        error.clear();
        check(!conversation_snapshot_bytes(view,ss,g,&unloaded,empty_estimate,error) &&
              error.find("byte estimate (the draft part") != std::string::npos,
              "#4384: a byte estimate that fails names the part it failed on");
        check(conversation_snapshot_sources(meta,sources,view,ss,g,nullptr,error), "disk save without an MTP drafter");
        check(conversation_snapshot_save(without_draft,view,ss,g,nullptr,error), "capture reference without draft");
        check(meta.kv.empty() && sources.size()==without_draft.kv.size() &&
              sources.size()==(size_t)ss.qsa_alloc, "disk sources contain only initialized session layers");
        for (size_t j=0;j<sources.size();++j) {
            const auto& kv=without_draft.kv[j];
            const std::array<const ConversationBuffer*,5> parts={&kv.k,&kv.v,&kv.k_scale,&kv.v_scale,&kv.pooled};
            for (size_t i=0;i<parts.size();++i) {
                std::vector<uint8_t> actual(sources[j].sizes[i]), expected(parts[i]->size());
                check(sources[j].sizes[i]==parts[i]->size(), "no-draft source part size");
                check(sources[j].read(i,0,actual.data(),actual.size()) &&
                      parts[i]->read(expected.data(),0,expected.size()) && actual==expected,
                      "no-draft disk source matches captured bytes");
            }
        }
        SessionReadLimits limits, with_draft;
        check(conversation_session_read_limits(limits,ss,g,nullptr,96,1,error), "no-draft read limits");
        check(conversation_session_read_limits(with_draft,ss,g,draft.st,96,1,error), "draft read limits unchanged");
        check(limits.max_kv_layers==(uint64_t)ss.qsa_alloc && limits.max_kv_bytes.size()==limits.max_kv_layers &&
              with_draft.max_kv_layers==limits.max_kv_layers+1, "read limits omit exactly the absent draft layer");
        for (size_t j=0;j<limits.max_kv_bytes.size();++j)
            check(limits.max_kv_bytes[j]==with_draft.max_kv_bytes[j], "main layer byte bounds unchanged");
        check(conversation_snapshot_validate(without_draft,ss,g,nullptr,error), "no-draft snapshot validates");
        check(!conversation_snapshot_validate(without_draft,ss,g,draft.st,error) &&
              !conversation_snapshot_validate(full,ss,g,nullptr,error), "draft-presence mismatch rejected in both directions");
        check(conversation_snapshot_restore(without_draft,ss,g,nullptr,error)==ConversationRestore::restored,
              "no-draft restore through host transfer backend");
    }
    reuse = {full.kv,9,9};
    reuse.kv.back().k.pop_back();
    copy_calls = sync_calls = 0;
    check(!conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.st,peak,error), "malformed retained draft rejected before admission");
    check(!copy_calls && !sync_calls, "invalid retained storage performs no CUDA calls");
    reuse = {full.kv,9,9};
    fail_copy = copy_calls + 1;
    SavedConversation unpublished;
    check(!conversation_snapshot_save(unpublished,view,ss,g,draft.st,error,std::move(reuse)), "incremental capture copy failure is reported");
    check(unpublished.kv.empty() && unpublished.live.ids.empty(), "failed incremental capture cannot publish a partial image");
#endif
}
}

int main() {
    for (int format : {0,1,2}) for (int experts : {256,512})
        for (bool zero_qsa : {false,true}) for (bool ple : {false,true}) fixture(format,experts,zero_qsa,ple);
    std::printf("conversation_validation_test: %d host-only checks passed\n", checks);
}
