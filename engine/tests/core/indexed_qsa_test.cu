// Compare rotating sparse decode windows against independent Q4_0 sessions.
// Build with the engine's STRATA_VERIFY_MAX_T and link with strata_kernels.
#include "strata/kernels/indexed_qsa.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/mtp_batch.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/window_limits.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../../src/kernels/cuda/draft_rank.cuh"

using namespace strata::kernels;

// Every Boolean threshold of four ordered eight-element chains is one
// of 9^4 patterns. Verify all 32 ranks of each, including every tie.
__global__ void check_draft_ranks(int* errors) {
    const int lane = threadIdx.x;
    int code = blockIdx.x, key = 0, ones = 0;
    for (int row = 0; row < 4; ++row) {
        const int n = code % 9;
        code /= 9;
        if (row == lane / 8) key = int(lane % 8 < n);
        ones += n;
    }
    if (draft_rank::merge(key) != int(lane < ones)) atomicAdd(errors, 1);
}
static void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "indexed_qsa: %s\n", cudaGetErrorString(e));
    std::exit(1);
}
template<class T> static T* upload(const std::vector<T>& v) {
    T* d;
    ck(cudaMalloc(&d,v.size()*sizeof(T)));
    ck(cudaMemcpy(d,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    return d;
}
template<class T> static void same(const char* name, const T* x, const T* y, size_t n) {
    std::vector<T> a(n),b(n);
    ck(cudaMemcpy(a.data(),x,n*sizeof(T),cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(b.data(),y,n*sizeof(T),cudaMemcpyDeviceToHost));
    if (!std::memcmp(a.data(),b.data(),n*sizeof(T))) return;
    size_t i=0;
    while (i<n && !std::memcmp(&a[i],&b[i],sizeof(T))) ++i;
    std::fprintf(stderr,"%s differs at %zu\n",name,i);
    std::exit(2);
}

struct Graph {
    cudaGraph_t g{};
    cudaGraphExec_t exec{};
    size_t nodes=0;
    template<class F> Graph(cudaStream_t stream,F record) {
        ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        record();
        ck(cudaStreamEndCapture(stream,&g));
        ck(cudaGraphGetNodes(g,nullptr,&nodes));
        ck(cudaGraphInstantiate(&exec,g,0));
    }
    ~Graph() { cudaGraphExecDestroy(exec); cudaGraphDestroy(g); }
    void run(cudaStream_t s) const { ck(cudaGraphLaunch(exec,s)); }
};

static float time_us(const Graph& graph, cudaStream_t stream) {
    cudaEvent_t a,b;
    ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    graph.run(stream);
    ck(cudaEventRecord(a,stream));
    for (int i=0;i<40;++i) graph.run(stream);
    ck(cudaEventRecord(b,stream)); ck(cudaEventSynchronize(b));
    float ms;
    ck(cudaEventElapsedTime(&ms,a,b));
    ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    return ms*1000/40;
}

int main() {
    int* errors = upload(std::vector<int>{0});
    check_draft_ranks<<<9 * 9 * 9 * 9, 32>>>(errors);
    int failures;
    ck(cudaMemcpy(&failures, errors, sizeof failures, cudaMemcpyDeviceToHost));
    ck(cudaFree(errors));
    if (failures) { std::fprintf(stderr, "%d draft ranks differ\n", failures); return 2; }
    std::puts("draft ranks: all 6561 monotone Boolean tiles match");
    constexpr int W=kWindowMaxT, N=5, C=4096, B=C/4+2, D=128, H=24*256, KV=2*256;
    const auto s=qsa_real_shapes();
    const int cap=qsa_selection_width(C,s);
    const int stride=qsa_decode_attn_scratch_floats(cap,s);
    const int bytes=C*2*kv_q4_bytes_per_head(256);
    const float eps=qsa_rms_eps();
    const RopeScaling rope{};
    std::mt19937 rng(351);
    auto values=[&](int n) {
        std::vector<float> x(n);
        for (auto& f:x) f=std::uniform_real_distribution<float>(-0.4f,0.4f)(rng);
        return upload(x);
    };
    auto packed=[&] {
        std::vector<block_q4_0> blocks(bytes/sizeof(block_q4_0));
        for (auto& block:blocks) {
            block.d=0x3000u | (rng() & 0x83ffu);  // signed fp16 scales with magnitude in [1/8, 1/4)
            for (auto& code:block.qs) code=uint8_t(rng());
        }
        return reinterpret_cast<uint8_t*>(upload(blocks));
    };
    auto* verdict=upload(std::vector<int32_t>(N*(W+2)));
    auto make_slots=[&] {
        std::vector<QsaSlot> v(N);
        for (int i=0;i<N;++i) {
            auto& x=v[i];
            std::vector<int32_t> pages(C/4);
            for (int j=0;j<C/4;++j) pages[j]=(j*37+i*11)%(C/4);
            x.kv.page_table=upload(pages);
            x.kv.k_q4=packed();
            x.kv.v_q4=packed();
            x.index={values(3*D),values(D),values(B*D),upload(std::vector<int32_t>{0})};
            x.snapshot=values(3*D);
            x.verdict=verdict+i*(W+2);
            x.rope_base=(i+1)*C;
        }
        return v;
    };
    const auto seed=rng;
    auto slots=make_slots();
    rng=seed;
    auto reference=make_slots();
    // The reference keeps its pooled keys contiguous. Scatter the same
    // values through the slot's permutation, including the moving spare.
    auto permute = [&](int i, bool initialize) {
        auto& x = slots[i];
        std::vector<int32_t> pages(C/4);
        std::vector<float> logical(B*D), physical(B*D);
        ck(cudaMemcpy(pages.data(), x.kv.page_table, pages.size()*4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(logical.data(), reference[i].index.pooled, B*D*4, cudaMemcpyDeviceToHost));
        physical = logical;
        for (int j=0;j<C/4;++j) std::memcpy(&physical[D*pages[j]], &logical[D*j], D*4);
        if (initialize) {
            x.index.pages = x.kv.page_table;
            ck(cudaMemcpy(x.index.pooled, physical.data(), B*D*4, cudaMemcpyHostToDevice));
        } else {
            ck(cudaMemcpy(logical.data(), x.index.pooled, B*D*4, cudaMemcpyDeviceToHost));
            if (std::memcmp(logical.data(), physical.data(), B*D*4)) {
                std::fprintf(stderr, "physical pooled keys differ in slot %d\n", i);
                std::exit(2);
            }
        }
    };
    for (int i=0;i<N;++i) permute(i, true);
    auto* table=upload(slots);
    auto* raw=values(W*D);
    auto* gamma=values(D);
    auto* k=values(W*KV);
    auto* v=values(W*KV);
    auto* q=values(W*H);
    auto* qi=values(W*4*D);
    auto *a=values(W*H), *b=values(W*H), *score=values(W*B), *ref_score=values(W*B);
    auto *ids=upload(std::vector<int32_t>(W*cap)), *other=upload(std::vector<int32_t>(W*cap));
    auto *steps=upload(std::vector<int32_t>(W*kStepCount)), *rows=upload(std::vector<int32_t>(W));
    float* scratch;
    ck(cudaMalloc(&scratch,W*stride*sizeof(float)));
    cudaStream_t cs;
    ck(cudaStreamCreateWithFlags(&cs,cudaStreamNonBlocking));
    for (int n=1;n<=W;++n) {
        QsaBatch batch{table,rows,n};
        Graph prepare(cs,[&] {
            qsa_prepare_q4(batch,raw,gamma,eps,k,v,steps,s,C,rope,cs);
            qsa_indexed_scores(batch,qi,steps,B,score,cs);
            qsa_indexed_topk(score,steps,n,B,cap,s,ids,scratch,stride,cs);
        });
        Graph attention(cs,[&] { qsa_indexed_attention(batch,q,ids,steps,cap,s,scratch,a,cs); });
        Graph commit(cs,[&] { qsa_commit_index(batch,raw,gamma,eps,C,rope,cs); });
        if (attention.nodes!=2 || commit.nodes!=1) return 3;
        for (int turn=0;turn<3;++turn) {
            std::vector<int> map(n), st(kStepCount*n), keep(N*(W+2),-1);
            // Same graph, different request lengths and slots. Cover all
            // 16 rows with at most five requests of width at most four.
            std::vector<int> starts;
            const int widths[][N]={{4,4,4,4,4},{1,4,3,4,4},{4,2,4,3,3}};
            for (int t=0;t<n;t+=widths[turn][starts.size()-1]) starts.push_back(t);
            starts.push_back(n);
            int group=0;
            for (int t=0;t<n;++t) {
                if (t==starts[group+1]) ++group;
                const int i=map[t]=(group+turn+1)%N, first=starts[group];
                const int pos=(i==4 ? 0 : i==3 ? 2047 : 3069+37*i)+t-first;
                qsa_step_fill(&st[t*kStepCount],pos,s);
                int* kp=&keep[i*(W+2)];
                kp[0]=1+(turn+i)%(starts[group+1]-first);
                if (t-first<kp[0]) kp[2+t-first]=pos;
            }
            ck(cudaMemcpy(rows,map.data(),n*4,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(steps,st.data(),st.size()*4,cudaMemcpyHostToDevice));
            ck(cudaMemcpy(verdict,keep.data(),keep.size()*4,cudaMemcpyHostToDevice));
            prepare.run(cs);
            attention.run(cs);
            for (size_t j=1;j<starts.size();++j) {
                const int t=starts[j-1], len=starts[j]-t;
                auto& r=reference[map[t]];
                auto& z=r.kv;
                ck(cudaMemcpyAsync(r.snapshot,r.index.tail,3*D*4,cudaMemcpyDeviceToDevice,cs));
                kv_append_q4_steps(const_cast<uint8_t*>(z.k_q4),const_cast<uint8_t*>(z.v_q4),z.page_table,
                                   steps+t*kStepCount,kStepCount,len,k+t*KV,v+t*KV,s,cs,nullptr);
                native_qsa_indexer_append_steps(raw+t*D,steps+t*kStepCount,kStepCount,len,
                                                 r.rope_base,gamma,eps,r.index,s,C,rope,cs);
                qsa_block_scores(r.index.pooled,r.index.dead,qi+t*4*D,steps+t*kStepCount,len,B,s,ref_score+t*B,cs);
            }
            qsa_block_topk(ref_score,steps,n,B,cap,s,other,cs);
            Graph per_row(cs,[&] {
                for (int t=0;t<n;++t)
                    qsa_decode_attn_batch(q+t*H,reference[map[t]].kv,other+t*cap,steps+t*kStepCount,
                                          cap,s,scratch+t*stride,b+t*H,1,cs);
            });
            per_row.run(cs);
            ck(cudaStreamSynchronize(cs));
            for (int t=0;t<n;++t) {
                same("scores",score+t*B,ref_score+t*B,1+st[t*kStepCount+kStepNBid]);
                same("selection",ids+t*cap,other+t*cap,st[t*kStepCount+kStepWidth]);
            }
            same("attention",a,b,n*H);
            if (!turn && (n==1 || n==4 || n==8 || n==W)) {
                const auto before=time_us(per_row,cs), after=time_us(attention,cs);
                std::printf("%d rows, attention nodes %zu -> %zu, %.2f -> %.2f us\n",
                            n,per_row.nodes,attention.nodes,before,after);
            }
            commit.run(cs);
            for (size_t g=1;g<starts.size();++g) {
                const int t=starts[g-1];
                auto& r=reference[map[t]];
                ck(cudaMemcpyAsync(r.index.tail,r.snapshot,3*D*4,cudaMemcpyDeviceToDevice,cs));
                for (int j=0;j<starts[g]-t;++j)
                    native_qsa_indexer_append(raw+(t+j)*D,r.verdict+2+j,r.rope_base,gamma,eps,r.index,s,C,rope,cs);
            }
            ck(cudaStreamSynchronize(cs));
            for (int i=0;i<N;++i) {
                const auto& x=slots[i]; const auto& r=reference[i];
                same("keys",x.kv.k_q4,r.kv.k_q4,bytes);
                same("values",x.kv.v_q4,r.kv.v_q4,bytes);
                same("tail",x.index.tail,r.index.tail,3*D);
                permute(i, false);
                same("dead",x.index.dead,r.index.dead,D);
                same("position",x.index.block_pos,r.index.block_pos,1);
            }
        }
    }
    // Reuse a captured selector across long, short and long rows.
    // Include a compact high bin, a tie wider than scratch, partially
    // selected blocks and all four possible tail weights.
    constexpr int deep = 262144, stride_b = deep / 4 + 2;
    std::vector<float> values_b(W * stride_b);
    for (int t = 0; t < W; ++t) {
        for (int j = 0; j < stride_b; ++j) {
            const unsigned r = (j * 7919u + 17u * t) & 65535u;
            values_b[t * stride_b + j] = t % 3 == 0 ? 0.f :
                t % 3 == 1 ? (r < 800 ? 1024.f : 1.f) : float(r);
        }
    }
    auto* logits = upload(values_b);
    Graph selection(cs, [&] {
        qsa_indexed_topk(logits, steps, W, stride_b, cap, s, ids, scratch, stride, cs);
    });
    auto check_selection = [&](int length) {
        std::vector<int32_t> st(W * kStepCount);
        for (int t = 0; t < W; ++t) qsa_step_fill(&st[t * kStepCount], length - 1 - (t % 4), s);
        ck(cudaMemcpy(steps, st.data(), st.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemsetAsync(ids, 0xa7, W * cap * 4, cs));
        ck(cudaMemsetAsync(other, 0xa7, W * cap * 4, cs));
        selection.run(cs);
        qsa_block_topk(logits, steps, W, stride_b, cap, s, other, cs);
        ck(cudaStreamSynchronize(cs));
        same("deep selection", ids, other, W * cap);
    };
    for (int length : {deep, 512, 98119, 32770, 32768, 32772}) check_selection(length);
    // Put the partial block above, at and below the 2051-cell cutoff.
    // With 512 full high blocks, tail weights 1, 2 and 3 can change
    // which bin is refined. Exercise both saturated bins, a compact
    // cutoff, a broad interior tie and values differing by one low bit.
    for (int length : {deep, 32772, 98120}) {
        for (int t=0;t<W;++t) {
            const int cells = length - (t % 4), n = (cells + 3) / 4;
            auto* row = values_b.data() + t * stride_b;
            for (int j=0;j<n;++j) {
                const uint32_t bits = 0x40000000u + (rng() & 0xfffffu);
                float close;
                std::memcpy(&close, &bits, sizeof close);
                switch ((t / 4 + length / 4) % 4) {
                case 0: row[j] = j < 512 ? 8.f : j < 610 ? 2.f : 1.f; break;
                case 1: row[j] = close; break;
                case 2: row[j] = (j % 5 == 0) ? 0x1p-100f : 0x1p-90f; break;
                default: row[j] = (j % 5 == 0) ? 0x1p90f : 0x1p100f; break;
                }
            }
            row[n-1] = length == deep ? 16.f : length == 32772 ? 2.f : 0.f;
        }
        ck(cudaMemcpy(logits, values_b.data(), values_b.size()*sizeof(float), cudaMemcpyHostToDevice));
        check_selection(length);
    }
    ck(cudaFree(logits));
#if STRATA_CUDA_DRAFT_EXIT
    // Wrap the slot pools to fill 128 chunks and a tail. Replay with a fully
    // masked row, a stopped row and a short row over stale draft partials.
    constexpr int lanes=MtpInputs::capacity, span=8192+3;
    const auto partials=qsa_decode_attn_scratch_floats(span,s);
    float* work;
    ck(cudaMalloc(&work,(lanes+1)*partials*sizeof(float)));
    std::vector<MtpRow> draft(lanes);
    std::vector<int32_t> cells(lanes*span);
    for (int t=0;t<lanes;++t) {
        draft[t].kv=slots[t].kv;
        draft[t].scratch=work+(lanes-t)*partials;
        // Cells 64..131 mask a whole chunk and part of its neighbor.
        ck(cudaMemsetAsync(const_cast<int32_t*>(draft[t].kv.page_table)+16,0xff,17*sizeof(int32_t),cs));
        for (int j=0;j<span;++j) cells[t*span+j]=(64*t+j)%C;
    }
    auto* draft_rows=upload(draft);
    auto* window=upload(cells);
    const int widths[][lanes]={{span,span,span,span},{8192,4,0,65}};
    for (int n=1;n<=lanes;++n) {
        Graph replay(cs,[&] { mtp_attention(draft_rows,n,q,window,steps,span,s,a,cs); });
        for (const auto& width:widths) {
            std::vector<int32_t> st(n*kStepCount);
            for (int t=0;t<n;++t) st[t*kStepCount+kStepWidth]=width[t];
            ck(cudaMemcpyAsync(steps,st.data(),st.size()*sizeof(int32_t),cudaMemcpyHostToDevice,cs));
            ck(cudaMemsetAsync(a,0xff,n*H*sizeof(float),cs));
            replay.run(cs);
            // Force the original unpacked chunk and scalar merge for each slot.
            for (int t=0;t<n;++t) {
                const auto* step=steps+t*kStepCount;
                qsa_decode_attn_chunks_only(q+t*H,slots[t].kv,window+t*span,step,span,s,work,1,0,cs);
                qsa_decode_attn_merge_only(step,span,s,work,b+t*H,1,0,cs);
            }
            ck(cudaStreamSynchronize(cs));
            same("draft attention",a,b,n*H);
        }
    }
    // A null selection reads the same recent suffix as the materialized
    // IDs, including nonaligned starts, masked pages, and stopped rows.
    Graph suffix(cs,[&] { mtp_attention(draft_rows,lanes,q,nullptr,steps,span,s,a,cs); });
    for (int start : {0, 3, 127, 2047}) {
        std::vector<int32_t> st(lanes*kStepCount);
        for (int t=0;t<lanes;++t) {
            const int width = t == 0 ? 0 : t == 1 ? 1 : t == 2 ? 65 : C - 2047;
            st[t*kStepCount+kStepNKv]=start+width;
            st[t*kStepCount+kStepWidth]=width;
            for (int j=0;j<width;++j) cells[t*span+j]=start+j;
        }
        ck(cudaMemcpyAsync(window,cells.data(),cells.size()*sizeof(int32_t),cudaMemcpyHostToDevice,cs));
        ck(cudaMemcpyAsync(steps,st.data(),st.size()*sizeof(int32_t),cudaMemcpyHostToDevice,cs));
        suffix.run(cs);
        mtp_attention(draft_rows,lanes,q,window,steps,span,s,b,cs);
        ck(cudaStreamSynchronize(cs));
        same("implicit draft suffix",a,b,lanes*H);
    }
    ck(cudaFree(window));
    ck(cudaFree(draft_rows));
    ck(cudaFree(work));
    std::puts("draft QSA: long and mixed Q4_0 windows bitwise identical to per-row reference");
#endif
    ck(cudaStreamDestroy(cs));
    std::printf("indexed QSA: %d replays bitwise identical including KV, selection and speculative commits\n",W*3);
}
