// Approximate, explicitly enabled independently of the certified page vote. A rotating tile
// supplies labels for ALL pages, including those omitted on the other tiles. No prediction
// becomes its own label. Only aggregate (exposures, selected non-anchor cells) pairs persist.
constexpr int LP_LAYERS = 16, LP_DEPTHS = 7, LP_BINS = 64;
constexpr int LP_WORDS = LP_LAYERS * LP_DEPTHS * LP_BINS * 2;
using LearnCount = unsigned long long;
__device__ LearnCount g_learn[LP_WORDS];
// The audit must advance across preparations. A 2048-row slice has only eight
// batches, so a slice-local counter would never sample tiles 8 through 15.
__device__ unsigned g_audit_phase[LP_LAYERS];

bool learned_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SELECT_LEARNED");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}

// One model per engine process. The profile base belongs to the configured model, like
// --expert-profile-save. Each GPU owns its counters. Flush at the existing stats boundary.
struct LearnedFile {
    std::mutex lock;
    bool initialized = false;
    std::string path;
    std::vector<LearnCount> values;
};

LearnedFile* learned_file() {
    static LearnedFile files[64];
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return nullptr;
    return &files[device];
}

void init_learning(cudaStream_t stream) {
    auto* f = learned_file();
    if (!f) return;
    std::lock_guard<std::mutex> guard(f->lock);
    if (f->initialized) return;
    f->initialized = true;
    const char* base = std::getenv("STRATA_SELECT_PROFILE");
    int device = 0;
    if (!base || !*base || cudaGetDevice(&device) != cudaSuccess) return;
    f->path = tp::profile_path(base, device);
    f->values.resize(LP_WORDS);
    const auto status = tp::read_profile(f->path, f->values.data(), LP_WORDS);
    if (status == tp::ProfileRead::Invalid) {
        std::fprintf(stderr, "strata: QSA profile invalid on GPU %d; learning in memory, leaving file intact\n", device);
        f->path.clear();
        return;
    }
    LearnCount seen = 0;
    if (status == tp::ProfileRead::Loaded) {
        for (int i = 0; i < LP_WORDS; i += 2) seen += f->values[i];
        // Finish the single restore before other nonblocking streams can pass the lock.
        if (cudaMemcpyToSymbolAsync(g_learn, f->values.data(), sizeof(g_learn), 0, cudaMemcpyHostToDevice, stream)
                != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess) {
            std::fprintf(stderr, "strata: QSA profile upload failed on GPU %d\n", device);
            f->path.clear();
            return;
        }
    }
    std::fprintf(stderr, "strata: QSA learned profile GPU %d restored %llu page observations\n", device, seen);
}

__device__ __forceinline__ int learned_offset(const Geo& geo, int n) {
    const int depth = min(LP_DEPTHS - 1, max(0, 31 - __clz((unsigned) max(1, n)) - 5));
    const int layer = min(LP_LAYERS - 1, max(0, geo.state->layer));
    return (layer * LP_DEPTHS + depth) * LP_BINS * 2;
}

// Bin the empirical rate of previously selected cells per audited tile. Log spacing
// distinguishes rare pages while covering 16*128 possible cells. Bin 0 is unseen.
__device__ __forceinline__ int learned_bin(GeoHistory h) {
    if (!h.samples) return 0;
    if (!h.cells) return 1;
    return min(LP_BINS - 1, 2 + (int) (5.f * log2f(1.f + (float) h.cells / h.samples)));
}

// Rank classes by *observed* next-tile loss. Spend at most one pooled block per query
// in predicted missed cells. The budget is an expectation, not a bound on actual misses.
__global__ void __launch_bounds__(256) learned_plan(Geo geo, const int32_t* steps, int nq, int budget) {
    if (!geo.state->prepared) return;
    const int t = threadIdx.x, n = steps[kStepNBid] / TC_NB;
    __shared__ int count[LP_BINS], limit[LP_BINS], cursor[LP_BINS];
    __shared__ float cost[LP_BINS];
    const int offset = learned_offset(geo, n);
    if (!t) {
        const int layer = min(LP_LAYERS - 1, max(0, geo.state->layer));
        geo.state->audit = atomicAdd(&g_audit_phase[layer], 1u) % (nq / TC_QT);
        atomicAdd(&g_tp_stats[tp::kLearnCalls], 1ull);
    }
    if (t < (nq + TC_QT - 1) / TC_QT) geo.skips[t] = 0;
    if (t < LP_BINS) {
        count[t] = cursor[t] = 0;
        const int j = offset + 2 * t;
        const LearnCount seen = atomicAdd(&g_learn[j], 0ull), hits = atomicAdd(&g_learn[j + 1], 0ull);
        // Cold start for a populated bin uses its own observed hit rate until the
        // first next-tile label arrives. No-history pages need a learned prior.
        cost[t] = seen ? (float) hits / (float) seen :
                  t == 0 ? tp_inf() : t == 1 ? 0.f : exp2f((float) (t - 1) / 5.f) - 1.f;
    }
    __syncthreads();
    for (int i = t; i < n; i += 256) {
        const int b = learned_bin(geo.history[i]);
        geo.history[i].bin = b;
        atomicAdd(&count[b], 1);
    }
    __syncthreads();
    if (t < LP_BINS) {
        float used = 0;
        int earlier = 0;
        for (int b = 0; b < LP_BINS; ++b) {
            if (count[b] && (cost[b] < cost[t] || (cost[b] == cost[t] && b < t))) {
                used += cost[b] * count[b];
                earlier += count[b];
            }
        }
        const int keep = (steps[kStepWidth] + TC_NB * R - 1) / (TC_NB * R);
        int take = min(count[t], max(0, n - keep - earlier));
        if (cost[t] > 0) take = (int) fminf((float) take, fmaxf(0.f, budget * TC_QT - used) / cost[t]);
        limit[t] = take;
    }
    __syncthreads();
    // Rotate equally ranked pages. The full audit covers the same proposed set as the live tiles.
    for (int i = t; i < n; i += 256) {
        auto& h = geo.history[(i + geo.state->batch) % n];
        h.omit = atomicAdd(&cursor[h.bin], 1) < limit[h.bin];
    }
}

// Read exactly one complete query tile after top-k. Its rows always used exact selection.
// Every other tile may omit a page, retaining its first key for both stride samplers.
__global__ void __launch_bounds__(256) learned_feedback(Geo geo, const int32_t* steps, const int32_t* selected,
                                                       int64_t cap, const int* tiles, int qtiles) {
    if (!geo.state->prepared) return;
    __shared__ int hits[tp::kGeometryMaxPages];
    __shared__ unsigned visits[LP_BINS], cells[LP_BINS];
    const int t = threadIdx.x, n = steps[kStepNBid] / TC_NB;
    const int row = geo.state->audit * TC_QT, width = steps[row * kStepCount + kStepWidth];
    const int offset = learned_offset(geo, n);
    if (t < LP_BINS) visits[t] = cells[t] = 0;
    for (int i = t; i < n; i += 256) hits[i] = 0;
    if (t < qtiles && geo.skips[t]) {
        atomicAdd(&g_tp_stats[tp::kLearnSkipped], (LearnCount) geo.skips[t]);
        if (tiles[t]) atomicAdd(&g_tp_stats[tp::kLearnRestored], (LearnCount) geo.skips[t]);
    }
    __syncthreads();
    for (int i = t; i < TC_QT * width; i += 256) {
        const int b = selected[(row + i / width) * cap + i % width] / R;
        if (b >= 0 && b < n * TC_NB && b % TC_NB) atomicAdd(&hits[b / TC_NB], 1);
    }
    __syncthreads();
    unsigned audited = 0, missed = 0, rescued = 0, corrected = 0;
    for (int i = t; i < n; i += 256) {
        auto& h = geo.history[i];
        atomicAdd(&visits[h.bin], 1u);
        if (hits[i]) atomicAdd(&cells[h.bin], (unsigned) hits[i]);
        ++h.samples;
        h.cells += hits[i];
        if (h.omit) ++audited;
        if (h.omit == 1) missed += hits[i];
        if (h.omit == 2) { ++rescued; corrected += hits[i]; }
    }
    __syncthreads();
    if (t < LP_BINS && visits[t]) {
        atomicAdd(&g_learn[offset + 2 * t], (LearnCount) visits[t]);
        atomicAdd(&g_learn[offset + 2 * t + 1], (LearnCount) cells[t]);
    }
    if (rescued) atomicAdd(&g_tp_stats[tp::kLearnRescued], (LearnCount) rescued);
    if (corrected) atomicAdd(&g_tp_stats[tp::kLearnCorrected], (LearnCount) corrected);
    if (audited) atomicAdd(&g_tp_stats[tp::kLearnAudited], (LearnCount) audited);
    if (missed) atomicAdd(&g_tp_stats[tp::kLearnMissed], (LearnCount) missed);
    if (!t) {
        atomicAdd(&g_tp_stats[tp::kLearnCells], (LearnCount) width * TC_QT);
        ++geo.state->batch;
    }
}
