// Specialized Hopper forward using the pinned FA3 mainloop's CuTe MMA,
// accumulator conversion and online softmax primitives (see build.py).
#include <cuda.h>
#include <cuda_pipeline.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cute/tensor.hpp>
#include "softmax.h"

// NVCC names Work in its generated host stub. Keep it out of anonymous namespaces.
namespace core_eval::hopper {
struct Part {
    int start, root, prefix, head, fold, first, n, slot;
    __device__ int token(int m) const { return (first + m) / fold; }
    __device__ int qhead(int m) const { return head + (first + m) % fold; }
    __device__ int extent() const { return n ? token(n-1) + 1 : 0; }
};
struct Work { Part a, b; int mode; };
static_assert(sizeof(Work) == 17 * sizeof(int));

// The N x D array is stored in N x 64 swizzled planes, also viewed
// transposed for the RS probability x V product. D is 64 or 128.
template<class E, int M, int D>
__device__ auto tile(E *p) {
    auto layout = cute::tile_to_shape(cute::GMMA::Layout_K_SW128_Atom<E>{}, cute::Shape<cute::Int<M>, cute::Int<D>>{});
    return cute::make_tensor(cute::make_smem_ptr(p), layout);
}

template<class E, int D, int N>
__device__ void stage(E *dst, const E *base, int start, int count,
                      int kv, int nk, const CUtensorMap *map, uint64_t *bar) {
    int lane = threadIdx.x % 32;
    if (count == N) {
        if (lane == 0) {
            uint32_t b = __cvta_generic_to_shared(bar);
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b) : "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(b), "r"(N*D*2) : "memory");
            #pragma unroll
            for (int col = 0; col < D; col += 64) {
                uint32_t dest = __cvta_generic_to_shared(dst + col*N);
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%2, %3}], [%4];"
                             :: "r"(dest),"l"(map),"r"(kv*D+col),"r"(start),"r"(b) : "memory");
            }
            int done;
            do {
                asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;"
                             " selp.b32 %0, 1, 0, p; }" : "=r"(done) : "r"(b) : "memory");
            } while (!done);
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(b) : "memory");
        }
    } else {
        // A TMA rectangle crossing a branch boundary could read a sibling.
        // cp.async zero-fills every invalid vector without touching that row.
        auto s = tile<E,N,D>(dst);
        for (int x = lane*8; x < N*D; x += 32*8) {
            int r = x/D, d = x%D;
            const E *src = r<count ? base + (int64_t(start+r)*nk+kv)*D+d : base;
            if (r<count) __pipeline_memcpy_async(&s(r,d),src,16);
            else __pipeline_memcpy_async(&s(r,d),src,16,16);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
    }
}

template<class E, int D, int N, class Acc>
__device__ __forceinline__ void update(E *q, E *k, E *v, Part f, int off, int count,
                                        bool prompt, bool first, float scale, float cap,
                                        int left, flash::Softmax<2> &soft, Acc &o) {
    using QK = cute::Shape<cute::_64,cute::Int<N>,cute::Int<D>>;
    using PV = cute::Shape<cute::_64,cute::Int<D>,cute::Int<N>>;
    auto qk = cute::make_tiled_mma(cute::GMMA::ss_op_selector<E,E,float,QK>());
    auto pv = cute::make_tiled_mma(cute::GMMA::rs_op_selector<E,E,float,PV,cute::GMMA::Major::K,cute::GMMA::Major::MN>());
    auto sq = tile<E,64,D>(q);
    auto sk = tile<E,N,D>(k);
    // PV reads (channel, token). Transpose the producer's strides, including
    // the second 64-channel plane at D128, and keep its swizzled pointer.
    auto stored_v = tile<E,N,D>(v);
    auto sv = cute::make_tensor(stored_v.data(), cute::select<1,0>(stored_v.layout()));
    auto a = qk.get_slice(0).partition_fragment_A(sq);
    auto b = qk.get_slice(0).partition_fragment_B(sk);
    auto scores = cute::partition_fragment_C(qk, cute::Shape<cute::_64,cute::Int<N>>{});
    flash::gemm<true,0>(qk,a,b,scores);
    auto ids = qk.get_slice(int(threadIdx.x)%128).partition_C(
        cute::make_identity_tensor(cute::Shape<cute::_64,cute::Int<N>>{}));
    #pragma unroll
    for (int j=0; j<cute::size(scores); ++j) {
        int m=cute::get<0>(ids(j)), n=cute::get<1>(ids(j));
        int pos=f.prefix+f.token(m), key=(prompt ? 0 : f.prefix)+off+n;
        float z=scores(j);
        if (cap>0) z=cap*tanhf(z*(scale/cap));
        bool valid=m<f.n && n<count && key<=pos && (left<0 || pos-key<=left);
        scores(j)=valid ? z : -INFINITY;
    }
    if (first) {
        soft.template max_get_scale<true,true>(scores);
        soft.template online_softmax<true,true>(scores);
    } else {
        auto alpha=soft.template max_get_scale<false,true>(scores);
        soft.rescale_o(o,alpha);
        soft.template online_softmax<false,true>(scores);
    }
    auto probs=cute::make_tensor(scores.data(),flash::convert_layout_acc_Aregs<decltype(pv)>(scores.layout()));
    auto p=cute::make_tensor_like<E>(probs);
    flash::convert_type_out(probs,p);
    auto vv=pv.get_slice(0).partition_fragment_B(sv);
    flash::gemm<false,0>(pv,p,vv,o);
}

// WGs 0 and 1 retain independent online softmax states. Warp 8 owns K/V.
// The two CTA barriers per stage protect both readers, even on odd tails.
template<class E, int D, int PrivateN>
__global__ void __launch_bounds__(288) branch_forward(const E *q, const E *k, const E *v, E *out, const Work *jobs,
        int nq, int nk, float scale, int left, float cap, bool prefix_only, float *parts,
        const __grid_constant__ CUtensorMap km, const __grid_constant__ CUtensorMap vm,
        const __grid_constant__ CUtensorMap kpriv, const __grid_constant__ CUtensorMap vpriv) {
    extern __shared__ __align__(1024) unsigned char storage[];
    __shared__ uint64_t bar;
    E *buf=reinterpret_cast<E*>(storage);
    Work job=jobs[blockIdx.x];
    int tid=threadIdx.x, wg=tid/128;
    Part f=wg==1 ? job.b : job.a;
    bool consumer=wg<2 && f.n>0;
    E *sq=buf+(wg==1 ? 64*D : 0);
    E *cache=buf+128*D;
    if (consumer) {
        auto s=tile<E,64,D>(sq);
        for (int x=(tid%128)*8; x<64*D; x+=128*8) {
            int m=x/D;
            auto src=m<f.n ? q+(int64_t(f.start+f.token(m))*nq+f.qhead(m))*D+x%D : q;
            if (m<f.n) __pipeline_memcpy_async(&s(m,x%D),src,16);
            else __pipeline_memcpy_async(&s(m,x%D),src,16,16);
        }
        __pipeline_commit();
        __pipeline_wait_prior(0);
    }
    using PV = cute::Shape<cute::_64,cute::Int<D>,cute::_128>;
    auto mma=cute::make_tiled_mma(cute::GMMA::rs_op_selector<E,E,float,PV,cute::GMMA::Major::K,cute::GMMA::Major::MN>());
    auto o=cute::partition_fragment_C(mma,cute::Shape<cute::_64,cute::Int<D>>{});
    cute::clear(o);
    flash::Softmax<2> soft((cap>0 ? 1.f : scale)*float(M_LOG2E));
    int kv=job.a.head/(nq/nk);
    bool first=true;
    __syncthreads();
    auto walk = [&](auto tile_n, bool prompt, const CUtensorMap *mk, const CUtensorMap *mv) {
        constexpr int N=decltype(tile_n)::value;
        bool dual=!prompt && job.mode==1;
        int stop=prompt ? job.a.prefix : max(job.a.extent(),job.b.extent());
        int earliest=job.a.token(0);
        if (job.b.n) earliest=min(earliest,job.b.token(0));
        int lo=left<0 ? 0 : max(0,(prompt ? job.a.prefix : 0)+earliest-left);
        for (int off=(lo/N)*N; off<stop; off+=N) {
            int available=dual ? f.extent() : stop;
            int count=min(N,available-off);
            bool active=consumer && count>0;
            if (tid>=256) {
                for (int b=0;b<1+int(dual);++b) {
                    Part x=b ? job.b : job.a;
                    int length=min(N,(dual ? x.extent() : stop)-off);
                    if (length<=0) continue;
                    E *dst=cache+b*2*N*D;
                    int start=(prompt ? x.root : x.start)+off;
                    stage<E,D,N>(dst,k,start,length,kv,nk,mk,&bar);
                    stage<E,D,N>(dst+N*D,v,start,length,kv,nk,mv,&bar);
                }
            }
            __syncthreads();
            if (active) {
                E *base=cache+(dual ? wg*2*N*D : 0);
                update<E,D,N>(sq,base,base+N*D,f,off,count,prompt,first,scale,cap,left,soft,o);
                first=false;
            }
            __syncthreads();
        }
    };
    if (prefix_only || job.a.slot<0) walk(cute::_128{},true,&km,&vm);
    if (!prefix_only) {
        if (!job.a.prefix) walk(cute::_128{},false,&km,&vm);
        else walk(cute::Int<PrivateN>{},false,&kpriv,&vpriv);
    }
    if (!consumer) return;
    auto norm=soft.finalize();
    soft.rescale_o(o,norm);
    auto coord=mma.get_slice(tid%128).partition_C(cute::make_identity_tensor(cute::Shape<cute::_64,cute::Int<D>>{}));
    #pragma unroll
    for (int j=0;j<cute::size(o);++j) {
        int m=cute::get<0>(coord(j)), col=cute::get<1>(coord(j));
        if (m>=f.n) continue;
        int h=f.qhead(m), t=f.token(m);
        float val=o(j);
        if (f.slot>=0) {
            // FP32 partial and natural-log partition mass for this answer.
            float *slot=parts+(int64_t(f.slot+t)*nq+h)*(D+1);
            float lse=soft.row_sum((m/8)%2);
            if (prefix_only) {
                slot[col]=val;
                if (col==0) slot[D]=lse;
                continue;
            }
            float z=fmaxf(lse,slot[D]), a=expf(slot[D]-z), b=expf(lse-z);
            val=(a*slot[col]+b*val)/(a+b);
        }
        out[(int64_t(f.start+t)*nq+h)*D+col]=E(val);
    }
}

template<class E,int D,int N>
void launch(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor jobs, int count,
            at::Tensor tmp, at::Tensor out, float scale, int left, float cap) {
    int nq=q.size(1), nk=k.size(1);
    auto map=[&](at::Tensor const& t, uint32_t width) {
        CUtensorMap m{};
        uint64_t dims[]={uint64_t(nk*D),uint64_t(t.size(0))}, strides[]={uint64_t(nk*D*2)};
        uint32_t box[]={64,width}, ones[]={1,1};
        auto type=std::is_same_v<E,cutlass::half_t> ? CU_TENSOR_MAP_DATA_TYPE_FLOAT16
                                                   : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
        TORCH_CHECK(cuTensorMapEncodeTiled(&m,type,2,t.data_ptr(),dims,strides,box,ones,
                    CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
                    CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS,
                    "cannot encode Hopper KV tensor map");
        return m;
    };
    auto km=map(k,128),vm=map(v,128),kp=map(k,N),vp=map(v,N);
    constexpr int bytes=(128+4*128)*D*2;
    C10_CUDA_CHECK(cudaFuncSetAttribute(branch_forward<E,D,N>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
    auto stream=at::cuda::getCurrentCUDAStream();
    for (int phase=0;phase<2;++phase) {
        int blocks=phase ? jobs.size(0)-count : count;
        if (!blocks) continue;
        auto work=reinterpret_cast<Work const*>(jobs.data_ptr<int>())+(phase ? count : 0);
        branch_forward<E,D,N><<<blocks,288,bytes,stream>>>(static_cast<E*>(q.data_ptr()),
            static_cast<E*>(k.data_ptr()),static_cast<E*>(v.data_ptr()),static_cast<E*>(out.data_ptr()),
            work,nq,nk,scale,left,cap,!phase,tmp.data_ptr<float>(),km,vm,kp,vp);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

at::Tensor branch_forward_host(at::Tensor q,at::Tensor k,at::Tensor v,at::Tensor jobs,int count,int scratch,
                   bool narrow,float scale,int left,float cap) {
    TORCH_CHECK(q.is_cuda() && q.dim()==3 && q.is_contiguous() && q.size(0)>0);
    c10::cuda::CUDAGuard guard(q.device());
    TORCH_CHECK(q.is_floating_point() && k.dim()==3 && k.sizes()==v.sizes()
        && q.size(0)==k.size(0) && q.size(2)==k.size(2) && k.size(1)>0 && q.size(1)%k.size(1)==0);
    TORCH_CHECK(q.scalar_type()==at::kBFloat16 || q.scalar_type()==at::kHalf);
    TORCH_CHECK(q.size(2)==64 || q.size(2)==128);
    TORCH_CHECK(jobs.dim()==2 && jobs.size(1)==17 && jobs.scalar_type()==at::kInt &&
                count>=0 && count<jobs.size(0) && scratch>=0 && scratch<=q.size(0));
    TORCH_CHECK(k.scalar_type()==q.scalar_type() && v.scalar_type()==q.scalar_type());
    for (auto t : {k,v,jobs}) TORCH_CHECK(t.is_contiguous() && t.device()==q.device());
    auto tmp=at::empty({scratch,q.size(1),q.size(2)+1},q.options().dtype(at::kFloat));
    auto out=at::empty_like(q);
    auto dispatch=[&](auto element, auto dim, auto priv) {
        launch<decltype(element),decltype(dim)::value,decltype(priv)::value>(
            q,k,v,jobs,count,tmp,out,scale,left,cap);
    };
    auto typed=[&](auto x,auto d) {
        if (narrow) dispatch(x,d,cute::_64{}); else dispatch(x,d,cute::_128{});
    };
    auto run=[&](auto x) {
        if (q.size(2)==128) typed(x,cute::_128{}); else typed(x,cute::_64{});
    };
    if (q.scalar_type()==at::kBFloat16) run(cutlass::bfloat16_t{});
    else run(cutlass::half_t{});
    return out;
}
} // namespace core_eval::hopper

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("forward",&core_eval::hopper::branch_forward_host); }
