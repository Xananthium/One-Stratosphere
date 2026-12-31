// Link with strata_kernels, using the engine's STRATA_VERIFY_MAX_T.
// Replay each graph with different boundaries and slots, then commit accepted
// prefixes after the next window has overwritten the live slot IDs.
#include "strata/kernels/indexed_gdn.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;
static void ck(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "indexed_gdn_test: %s\n", cudaGetErrorString(e));
    std::exit(1);
}

template<class T> T* upload(const std::vector<T>& v) {
    T* d;
    ck(cudaMalloc(&d, v.size()*sizeof(T)));
    ck(cudaMemcpy(d, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static void equal(const float* a, const float* b, size_t n, const char* what) {
    std::vector<float> x(n), y(n);
    ck(cudaMemcpy(x.data(), a, n*4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(y.data(), b, n*4, cudaMemcpyDeviceToHost));
    if (std::memcmp(x.data(), y.data(), n*4)) {
        size_t i = 0;
        while (i < n && !std::memcmp(&x[i], &y[i], sizeof(float))) ++i;
        std::fprintf(stderr,"indexed_gdn_test: %s differs at %zu (%a vs %a)\n",what,i,x[i],y[i]);
        std::exit(2);
    }
}

template<class F> static cudaGraphExec_t capture(cudaStream_t stream, F record) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    record();
    ck(cudaStreamEndCapture(stream,&graph));
    ck(cudaGraphInstantiate(&exec,graph,0));
    ck(cudaGraphDestroy(graph));
    return exec;
}

static void timing();

// Replay one graph per total width. Move both input leases and their
// boundary without recapturing. The result must match one packed transfer.
static void test_handoff() {
    constexpr int N = strata::core::kCompiledGeometry.n_embd, H = strata::core::kCompiledGeometry.hc;
    constexpr int R = H*N, B = R+N+H, T = kVerifyMaxT;
    std::vector<int> ids(T), layout(GdnIndex::words(T));
    auto* map = upload(layout);
    std::vector<float> source(T*B);
    for (size_t i=0; i<source.size(); ++i) source[i]=float(i+1);
    auto* expected=upload(source);
    auto* local=upload(source);
    auto* out=upload(source);
    float *input, *device;
    ck(cudaHostAlloc(&input, 2*T*B*sizeof(float), cudaHostAllocMapped));
    ck(cudaHostGetDevicePointer(&device, input, 0));
    cudaStream_t stream;
    ck(cudaStreamCreate(&stream));
    for (int n=1; n<=T; ++n) {
        auto index=GdnIndex::view(nullptr,map,n);
        auto exec=capture(stream,[&] {
            indexed_handoff(index,device,nullptr,local,local+n*R,local+n*(R+N),stream);
        });
        for (int tail=0; tail<n; ++tail) for (int base : {0,T}) {
            std::fill_n(input,2*T*B,-1.f);
            const int a=n-tail;
            int offset=0;
            for (const int width : {R,N,H}) {
                std::copy_n(source.data()+n*offset,a*width,input+base*B+a*offset);
                std::copy_n(source.data()+n*offset+a*width,tail*width,input+(T-base)*B+tail*offset);
                offset+=width;
            }
            std::fill_n(ids.data(),a,0);
            std::fill_n(ids.data()+a,tail,1);
            GdnIndex::pack(layout.data(),ids.data(),n,base,tail,T-base);
            ck(cudaMemcpyAsync(map,layout.data(),GdnIndex::words(n)*4,cudaMemcpyHostToDevice,stream));
            ck(cudaMemsetAsync(local,0xff,n*B*4,stream));
            ck(cudaGraphLaunch(exec,stream));
            ck(cudaStreamSynchronize(stream));
            equal(local,expected,n*B,"joined mapped inputs");
        }
        GdnIndex::pack(layout.data(),ids.data(),n,0);
        ck(cudaMemcpyAsync(map,layout.data(),GdnIndex::words(n)*4,cudaMemcpyHostToDevice,stream));
        ck(cudaMemsetAsync(out,0xff,n*B*4,stream));
        indexed_handoff(index,nullptr,out,local,local+n*R,local+n*(R+N),stream);
        ck(cudaStreamSynchronize(stream));
        equal(out,expected,n*B,"packed output");
        ck(cudaGraphExecDestroy(exec));
    }
    ck(cudaFreeHost(input));
    ck(cudaFree(map));
    ck(cudaFree(out));
    ck(cudaFree(local));
    ck(cudaFree(expected));
    ck(cudaStreamDestroy(stream));
    std::printf("indexed hand-off: %d graph replays and %d packed writes bitwise equal\n", T*(T+1), T);
}

int main(int argc, char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--timing")) {
        timing();
        return 0;
    }
    test_handoff();
    constexpr int hk=2, hv=4, S=128, V=S*hv, C=2*S*hk+V;
    constexpr int slots=16, stride=2+kVerifyMaxT, layer=256, batch=kVerifyMaxT;
    constexpr int layers=2, step=S*V+3*C, cells=layer+layers*step+64;
    constexpr int rows=2*batch, turns=6;
    constexpr float eps=1e-6f;
    std::mt19937 gen(1701);
    auto data = [&](int n, float bias=0) {
        std::vector<float> v(n);
        std::normal_distribution<float> normal(bias,0.12f);
        for (auto& x:v) x=normal(gen);
        return upload(v);
    };
    auto* state=data(slots*cells);
    auto* ref=data(slots*cells);
    ck(cudaMemcpy(ref,state,slots*cells*4,cudaMemcpyDeviceToDevice));
    auto* input=data(layers*batch*C);
    auto* w=data(4*C);
    auto* gate=data(layers*batch*hv,-0.5f);
    auto* beta=data(layers*batch*hv,0.4f);
    auto* z=data(layers*batch*V);
    auto* gamma=data(S,1);
    auto *h=data(layers*batch*C), *href=data(layers*batch*C);
    auto *y=data(layers*batch*V), *yref=data(layers*batch*V);
    constexpr auto count=GdnReplay::floats(layers*rows,C,hk,hv);
    auto updates=GdnReplay::view(data(count),layers,rows,C,hk,hv);
    auto* guard=data(batch*C);
    ck(cudaMemset(guard,0xff,batch*C*4));
    constexpr int N=NG_N_EMBD, D=NG_HC_DIM, HS=NG_HIST*D, HC=D/N, HB=D+N+HC;
    auto *hist=data(slots*HS), *href_ple=data(slots*HS), *snap=data(batch*HS);
    auto *key=data(batch*D), *kref=data(batch*D), *value=data(batch*N);
    auto *hidden=data(batch*D), *hprev=data(batch*D), *norm=data(batch*D);
    auto *gated=data(batch*D), *pgate=data(batch*HC), *tmp=data(batch*D);
    auto *wire=data(2*batch*HB), *back=data(2*batch*HB);
    auto *bo=data(batch*N), *inj=data(batch*HC);
    PleWeights pw{};
    pw.norm_key=data(D,1); pw.norm_query=data(D,1); pw.norm_conv=data(D,1);
    pw.conv1d_f16=upload(std::vector<uint16_t>(4*D,0x3400));  // 0.25
    ck(cudaMemcpy(href_ple,hist,slots*HS*4,cudaMemcpyDeviceToDevice));
    std::vector<int> ids(batch), accepted(slots*stride), layout(GdnIndex::words(batch));
    auto *live=upload(layout), *saved=upload(layout), *keep=upload(accepted);
    int32_t *verdict, *mapped;
    ck(cudaHostAlloc(&verdict,accepted.size()*4,cudaHostAllocMapped));
    ck(cudaHostGetDevicePointer(&mapped,verdict,0));
    std::vector<GdnSlot> bases(slots);
    for (int i=0;i<slots;++i) bases[i]={state+i*cells,keep+i*stride,hist+i*HS};
    auto* table=upload(bases);
    cudaStream_t stream;
    ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    auto* before=data(slots*cells);
    for (bool single : {false,true}) for (int n=1;n<=batch;++n) {
        updates.commit_single_matrix=single;
        auto index=GdnIndex::view(table,live,n), commit=GdnIndex::view(table,saved,n);
        index.layer=commit.layer=layer;
        auto verify=capture(stream,[&] {
            indexed_handoff(index,wire,nullptr,hidden,bo,inj,stream);
            indexed_handoff(index,nullptr,back,hidden,bo,inj,stream);
            native_ple_indexed(index,key,hidden,value,pw,norm,gated,pgate,stream);
            for (int l=0;l<layers;++l) {
                const int f=l*batch;
                auto save=updates.layer(l,C,hk,hv);
                index.layer=layer+l*step;
                gdn_indexed_conv(index,input+f*C,w,h+f*C,C,hk,hv,eps,stream,save);
                gdn_indexed_step(index,h+f*C,C,gate+f*hv,beta+f*hv,z+f*V,gamma,eps,y+f*V,hk,hv,stream,save);
            }
            ck(cudaMemcpyAsync(saved,live,4*GdnIndex::words(n),cudaMemcpyDeviceToDevice,stream));
            ck(cudaMemsetAsync(live,0xff,4*GdnIndex::words(n),stream)); // next launch overwrites the live map
        });
        auto apply=capture(stream,[&] {
            indexed_verdicts(commit,keep,mapped,stride,stream);
            gdn_indexed_commit_layers(commit,updates,layers,step,C,hk,hv,stream);
            native_ple_commit(commit,norm,stream);
        });
        for (int turn=0;turn<turns;++turn) {
            std::vector<int> starts;
            std::fill_n(verdict,accepted.size(),-1);  // unrelated slots must not change
            for (int t=0;t<n;) {
                const int i=starts.size(), b=(i*5+turn*7)%slots;
                const int len=std::min(n-t,turn==0 ? 1 : turn==1 ? 4 : turn==5 ? n : (i+turn)%4+1);
                starts.push_back(t);
                for (int j=0;j<stride;++j)
                    accepted[b*stride+j]=verdict[b*stride+j]=j ? 1000*turn+b+j : turn==5 ? len : 1+(i+turn)%len;
                for (int j=0;j<len;++j) ids[t++]=b;
            }
            starts.push_back(n);
            const int base=(turn%2)*batch;
            GdnIndex::pack(layout.data(),ids.data(),n,base);
            ck(cudaMemcpyAsync(live,layout.data(),GdnIndex::words(n)*4,cudaMemcpyHostToDevice,stream));
            ck(cudaMemcpyAsync(kref,key,n*D*4,cudaMemcpyDeviceToDevice,stream));
            ck(cudaMemcpyAsync(hprev,wire+base*HB,n*D*4,cudaMemcpyDeviceToDevice,stream));
            ck(cudaMemsetAsync(back,0,2*batch*HB*4,stream));
            ck(cudaMemsetAsync(updates.qkv,0xff,count*4,stream));
            ck(cudaGraphLaunch(verify,stream));
            ck(cudaStreamSynchronize(stream));
            ck(cudaMemcpy(before,ref,slots*cells*4,cudaMemcpyDeviceToDevice));
            for (int l=0;l<layers;++l) {
                const auto u=updates.layer(l,C,hk,hv);
                equal(input+l*batch*C,u.qkv+base*C,n*C,"saved raw QKV");
                // A different group may still be waiting for its verdict.
                const int other=batch-base;
                equal(u.qkv+other*C,guard,batch*C,"other group's QKV");
                equal(u.key+other*hk*S,guard,batch*hk*S,"other group's keys");
                equal(u.delta+other*V,guard,batch*V,"other group's updates");
                equal(u.decay+other*hv,guard,batch*hv,"other group's decay");
                // Poison every rejected suffix. A replay using the full
                // sequence or another slot's accepted length will read NaNs.
                for (size_t i=1;i<starts.size();++i) {
                    const int f=starts[i-1], end=f+accepted[ids[f]*stride], rejected=starts[i]-end;
                    if (!rejected) continue;
                    auto poison=[&](float* p, int width) {
                        ck(cudaMemsetAsync(p+(base+end)*width,0xff,rejected*width*4,stream));
                    };
                    poison(u.qkv,C);
                    poison(u.key,hk*S);
                    poison(u.delta,V);
                    poison(u.decay,hv);
                }
            }
            for (size_t i=1;i<starts.size();++i) {
                const int f=starts[i-1], b=ids[f], nt=starts[i]-f;
                float* ph=href_ple+b*HS;
                native_ple_postops_batch_snap(kref+f*D,hprev+f*D,value+f*N,ph,pw,tmp,gated,pgate,nt,snap,stream);
                ck(cudaMemcpyAsync(ph,snap+(accepted[b*stride]-1)*HS,HS*4,cudaMemcpyDeviceToDevice,stream));
                for (int l=0;l<layers;++l) {
                    const int row=l*batch+f;
                    float* st=ref+b*cells+layer+l*step;
                    auto* k=mapped+stride*b;
                    gdn_conv_l2_multi(st+S*V,input+row*C,w,href+row*C,C,2*hk,eps,nt,stream);
                    gdn_step_norm_multi(st,href+row*C,C,gate+row*hv,beta+row*hv,z+row*V,gamma,eps,
                                        yref+row*V,hk,hv,nt,nullptr,stream);
                    gdn_conv_commit(st+S*V,input+row*C,C,k,stream);
                    gdn_step_norm_multi(st,href+row*C,C,gate+row*hv,beta+row*hv,z+row*V,gamma,eps,
                                        yref+row*V,hk,hv,nt,k,stream,nt);
                    if (single && nt==1) {
                        // Only the mandatory matrix can change before retirement.
                        ck(cudaMemcpyAsync(before+b*cells+layer+l*step,st,S*V*4,cudaMemcpyDeviceToDevice,stream));
                        ck(cudaMemsetAsync(updates.layer(l,C,hk,hv).delta+(base+f)*V,0xff,V*4,stream));
                    }
                }
            }
            ck(cudaStreamSynchronize(stream));
            equal(state,before,slots*cells,"state before verdict");
            ck(cudaGraphLaunch(apply,stream));
            ck(cudaStreamSynchronize(stream));
            std::vector<int> actual(accepted.size());
            ck(cudaMemcpy(actual.data(),keep,actual.size()*4,cudaMemcpyDeviceToHost));
            if (actual!=accepted) return 3;
            equal(wire+base*HB,back+base*HB,n*HB,"pipeline transfer");
            for (int l=0;l<layers;++l) {
                equal(h+l*batch*C,href+l*batch*C,n*C,"convolution");
                equal(y+l*batch*V,yref+l*batch*V,n*V,"recurrent output");
            }
            equal(state,ref,slots*cells,"committed state and history");
            equal(hidden,hprev,n*D,"PLE residual");
            equal(hist,href_ple,slots*HS,"PLE history");
        }
        ck(cudaGraphExecDestroy(verify));
        ck(cudaGraphExecDestroy(apply));
    }
    ck(cudaFreeHost(verdict));
    ck(cudaStreamDestroy(stream));
    std::printf("indexed GDN: %d replays bitwise identical including PLE, transfers and partial commits\n",2*turns*batch);
}

// Optional, synthetic --timing only. Compare the full indexed verify/save/commit
// sequence in a captured graph. Both paths see the same inputs and advance
// independent states the same number of times. No model, sampling or transfers.
static void timing() {
    constexpr int hk=16, hv=48, S=128, V=hv*S, C=2*hk*S+V;
    constexpr int layers=4, slots=4, step=S*V+3*C, cells=slots*layers*step;
    constexpr int rows=kVerifyMaxT, total=layers*rows;
    constexpr float eps=1e-6f;
    std::mt19937 gen(1701);
    auto data=[&](size_t count,float bias=0) {
        std::normal_distribution<float> normal(bias,0.12f);
        std::vector<float> v(count);
        for (auto& x:v) x=normal(gen);
        return upload(v);
    };
    auto* input=data(total*C);
    auto* w=data(4*C);
    auto* gate=data(total*hv,-0.5f);
    auto* beta=data(total*hv,0.4f);
    auto* z=data(total*V);
    auto* gamma=data(S,1);
    auto* h=data(total*C);
    auto *raw=data(total*C), *conv=data(total*C), *a=data(total*hv), *b=data(total*hv);
    auto updates=GdnReplay::view(data(GdnReplay::floats(total,C,hk,hv)),layers,rows,C,hk,hv);
    float* y[]={data(total*V),data(total*V)};
    float* state[2];
    for (auto& st:state) {
        ck(cudaMalloc(&st,cells*sizeof(float)));
        ck(cudaMemset(st,0x3c,cells*sizeof(float)));
    }
    cudaStream_t stream;
    cudaEvent_t begin,end;
    ck(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    ck(cudaEventCreate(&begin));
    ck(cudaEventCreate(&end));
    for (int n:{slots,rows}) {
        const int len=n/slots;
        std::vector<int> ids(n),accepted(slots),layout(GdnIndex::words(n));
        for (int i=0;i<n;++i) ids[i]=i/len;
        for (int i=0;i<slots;++i) accepted[i]=1+i%len;
        GdnIndex::pack(layout.data(),ids.data(),n,0);
        auto *live=upload(layout), *keep=upload(accepted);
        cudaGraphExec_t exec[2];
        GdnSlot* table[2];
        for (int path=0;path<2;++path) {
            std::vector<GdnSlot> bases(slots);
            for (int i=0;i<slots;++i) bases[i]={state[path]+i*layers*step,keep+i};
            table[path]=upload(bases);
            auto index=GdnIndex::view(table[path],live,n);
            exec[path]=capture(stream,[&] {
                for (int l=0;l<layers;++l) {
                    const int f=l*rows;
                    index.layer=l*step;
                    auto save=path ? updates.layer(l,C,hk,hv) : GdnReplay{};
                    gdn_indexed_conv(index,input+f*C,w,h+f*C,C,hk,hv,eps,stream,save);
                    gdn_indexed_step(index,h+f*C,C,gate+f*hv,beta+f*hv,z+f*V,gamma,eps,
                                     y[path]+f*V,hk,hv,stream,save);
                }
                if (path) {
                    index.layer=0;
                    gdn_indexed_commit_layers(index,updates,layers,step,C,hk,hv,stream);
                } else {
                    for (int l=0;l<layers;++l) {
                        auto copy=[&](float* dst, const float* src, int width) {
                            const int off=l*rows*width;
                            ck(cudaMemcpyAsync(dst+off,src+off,n*width*4,cudaMemcpyDeviceToDevice,stream));
                        };
                        copy(raw,input,C);
                        copy(conv,h,C);
                        copy(a,gate,hv);
                        copy(b,beta,hv);
                    }
                    for (int l=0;l<layers;++l) {
                        const int f=l*rows;
                        index.layer=l*step;
                        gdn_indexed_commit(index,raw+f*C,conv+f*C,C,a+f*hv,b+f*hv,hk,hv,stream);
                    }
                }
            });
        }
        ck(cudaStreamSynchronize(nullptr));
        for (int i=0;i<4;++i) ck(cudaGraphLaunch(exec[i%2],stream));
        constexpr int rounds=4, reps=4;
        float ms[2]={};
        for (int round=0;round<rounds;++round) {
            for (int j=0;j<2;++j) {
                const int path=(round+j)%2;
                ck(cudaEventRecord(begin,stream));
                for (int i=0;i<reps;++i) ck(cudaGraphLaunch(exec[path],stream));
                ck(cudaEventRecord(end,stream));
                ck(cudaEventSynchronize(end));
                float elapsed;
                ck(cudaEventElapsedTime(&elapsed,begin,end));
                ms[path]+=elapsed;
            }
        }
        equal(state[0],state[1],cells,"timed state and history");
        for (int l=0;l<layers;++l)
            equal(y[0]+l*rows*V,y[1]+l*rows*V,n*V,"timed outputs");
        std::printf("indexed GDN synthetic hk=%d hv=%d layers=%d slots=%d rows=%d "
                    "bitwise equal, %d graphs/path, mean verify+save+commit us: old %.2f solved %.2f\n",
                    hk,hv,layers,slots,n,rounds*reps,ms[0]*1000/(rounds*reps),ms[1]*1000/(rounds*reps));
        for (int path=0;path<2;++path) {
            ck(cudaGraphExecDestroy(exec[path]));
            ck(cudaFree(table[path]));
        }
        ck(cudaFree(live));
        ck(cudaFree(keep));
    }
    ck(cudaEventDestroy(begin));
    ck(cudaEventDestroy(end));
    ck(cudaStreamDestroy(stream));
}
