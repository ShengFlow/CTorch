#include "optim/SGD.h"
#include "kernels/kernels.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// Compiled with FP contraction and unsafe algebraic transformations off.
// The public arithmetic contract applies to every element, including tails.
namespace ct::optim {
namespace detail {
// Borrow the installed gradient only for the duration of sgdStep. grad()
// would allocate a zero tensor when missing, masking a broken backward edge.
struct SgdAccess {
    static Tensor* gradient(Tensor& p) noexcept { return p._autograd_meta._grad.get(); }
};
}
namespace {
using U = std::uint32_t;
struct Binding {float *p,*g;size_t n;};
struct Interval {
    std::uintptr_t begin,end;
    bool gradient;
};
Interval interval(float* ptr,size_t n,bool gradient) {
    const auto base=reinterpret_cast<std::uintptr_t>(ptr);
    if(n>(UINTPTR_MAX-base)/sizeof(float))throw std::invalid_argument("SGD: range overflow");
    return {base,base+n*sizeof(float),gradient};
}
// Small models fit on the stack. A single sort, rather than pairwise
// comparisons, bounds alias validation for large parameter lists.
bool hasSharedGradients(Interval* v,size_t count) {
    if(count<2)return false;
    std::sort(v,v+count,[](const auto& x,const auto& y){return x.begin<y.begin;});
    std::uintptr_t written=0,read=0;
    bool shared=false;
    for(size_t i=0;i<count;++i) {
        const auto& x=v[i];
        if(x.begin<written || (!x.gradient && x.begin<read))
            throw std::invalid_argument("SGD: parameter overlap");
        if(x.gradient) {
            shared|=x.begin<read;
            read=std::max(read,x.end);
        } else written=x.end;
    }
    return shared;
}
bool valid(const Tensor& t,size_t n) {
    return t.device()==DeviceType::kCPU && t.dtype()==DType::kFloat &&
           !t.isLazyBox() && t.is_contiguous() &&
           (!n || (t.storage().device()==DeviceType::kCPU && t.storage().dtype()==DType::kFloat &&
                   !t.storage().empty() && t.check_storage_offset()));
}

template<bool fused> inline float step(float p,float g,float lr) {
    if constexpr(fused)return std::fma(-lr,g,p);
    return p-g*lr;
}

// Maxima of sign-stripped IEEE encodings catch NaN and infinity even in
// callers built with fast-math. The bound avoids redoing normal updates.
template<bool fused> void validate(const Binding& a,float lr) {
    U maxP=0,maxG=0;
    for(size_t i=0;i<a.n;++i) {
        maxP=std::max(maxP,std::bit_cast<U>(a.p[i])&0x7fffffffu);
        maxG=std::max(maxG,std::bit_cast<U>(a.g[i])&0x7fffffffu);
    }
    if(std::max(maxP,maxG)>=0x7f800000u)
        throw std::domain_error("SGD: nonfinite parameter or gradient");
    const double bound=double(std::bit_cast<float>(maxP))+double(lr)*std::bit_cast<float>(maxG);
    if(bound<double(std::numeric_limits<float>::max())*.5)return;
    for(size_t i=0;i<a.n;++i)
        if(!std::isfinite(step<fused>(a.p[i],a.g[i],lr)))
            throw std::overflow_error("SGD: nonfinite update");
}

template<bool fused,bool audit,bool clear>
void apply(const Binding& a,float lr,SgdStats* result) noexcept {
    auto* p=a.p;
    auto* g=a.g;
    size_t i=0;
    double sq=0,delta=0;
#if defined(__aarch64__)
    float64x2_t squares[4]{},changes[4]{};
    for(;i+8<=a.n;i+=8) {
        for(unsigned r=0;r<2;++r) {
            const auto x=vld1q_f32(p+i+4*r),v=vld1q_f32(g+i+4*r);
            float32x4_t next;
            if constexpr(fused)next=vfmsq_n_f32(x,v,lr);
            else next=vsubq_f32(x,vmulq_n_f32(v,lr));
            vst1q_f32(p+i+4*r,next);
            if constexpr(clear)vst1q_f32(g+i+4*r,vdupq_n_f32(0.f));
            if constexpr(audit) {
                auto lo=[](float32x4_t f){return vcvt_f64_f32(vget_low_f32(f));};
                auto hi=[](float32x4_t f){return vcvt_high_f64_f32(f);};
                squares[2*r]=vfmaq_f64(squares[2*r],lo(v),lo(v));
                squares[2*r+1]=vfmaq_f64(squares[2*r+1],hi(v),hi(v));
                changes[2*r]=vaddq_f64(changes[2*r],vabdq_f64(lo(x),lo(next)));
                changes[2*r+1]=vaddq_f64(changes[2*r+1],vabdq_f64(hi(x),hi(next)));
            }
        }
    }
    if constexpr(audit) {
        auto total=[](const float64x2_t* a) {
            return vaddvq_f64(vaddq_f64(vaddq_f64(a[0],a[1]),vaddq_f64(a[2],a[3])));
        };
        sq=total(squares);delta=total(changes);
    }
#endif
    for(;i<a.n;++i) {
        const float x=p[i],v=g[i],next=step<fused>(x,v,lr);
        p[i]=next;
        if constexpr(clear)g[i]=0.f;
        if constexpr(audit) {
            sq+=double(v)*v;
            delta+=std::abs(double(next)-x);
        }
    }
    if constexpr(audit)*result={sq,delta};
}

template<bool fused,bool audit> void update(std::span<Binding> bindings,float lr,
                                           bool clear,bool shared,SgdStats* stats) {
    for(const auto& b:bindings)validate<fused>(b,lr);
    for(size_t i=0;i<bindings.size();++i) {
        auto* row=audit?stats+i:nullptr;
        if(clear&&!shared)apply<fused,audit,true>(bindings[i],lr,row);
        else apply<fused,audit,false>(bindings[i],lr,row);
    }
    if(clear && shared)for(const auto& b:bindings)if(b.n)std::fill_n(b.g,b.n,0.f);
}
} // namespace

void sgdStep(std::span<Tensor* const> params,float lr,SgdOptions options,std::span<SgdStats> stats) {
    const auto n=params.size();
    if(!std::isfinite(lr)||lr<0)throw std::invalid_argument("SGD: invalid learning rate");
    if(options.arithmetic!=SgdArithmetic::Separate && options.arithmetic!=SgdArithmetic::Fused)
        throw std::invalid_argument("SGD: invalid arithmetic");
    if(!stats.empty() && stats.size()!=n)throw std::invalid_argument("SGD: stats length mismatch");
    if(n>SIZE_MAX/2)throw std::invalid_argument("SGD: parameter count overflow");
    constexpr size_t local=16;
    std::array<Binding,local> smallBindings;
    std::array<Interval,local*2> smallRanges;
    std::vector<Binding> extraBindings;
    std::vector<Interval> extraRanges;
    if(n>local) {extraBindings.resize(n);extraRanges.resize(2*n);}
    auto* values=n<=local?smallBindings.data():extraBindings.data();
    auto* spans=n<=local?smallRanges.data():extraRanges.data();
    size_t count=0;
    for(size_t i=0;i<n;++i) {
        auto* p=params[i];
        if(!p)throw std::invalid_argument("SGD: null parameter");
        auto* g=detail::SgdAccess::gradient(*p);
        if(!g)throw std::invalid_argument("SGD: missing gradient");
        size_t length=p->numel();
        if(p->sizes()!=g->sizes() || !valid(*p,length) || !valid(*g,length))
            throw std::invalid_argument("SGD: require matching dense CPU float32 tensors");
        if(!length) {values[i]={nullptr,nullptr,0};continue;}
        auto* x=p->data_write<float>();
        auto* y=g->data_write<float>();
        if(!x || !y)throw std::invalid_argument("SGD: missing storage");
        values[i]={x,y,length};
        spans[count++]=interval(x,length,false);
        spans[count++]=interval(y,length,true);
    }
    const bool shared=hasSharedGradients(spans,count);
    const bool fuse=options.arithmetic==SgdArithmetic::Fused;
    auto fn=stats.empty() ? (fuse?update<true,false>:update<false,false>)
                          : (fuse?update<true,true>:update<false,true>);
    fn({values,n},lr,options.clear_grad,shared,stats.data());
}
} // namespace ct::optim

// Preserve the existing fused ABI and leave gradient clearing to its callers.
namespace ct::kernels::simd {
void sgd_fused_update(Tensor** params,size_t count,float lr) {
    ct::optim::sgdStep({params,count},lr,{ct::optim::SgdArithmetic::Fused,false});
}
}
extern "C" void sgd_fused_update_6params(Tensor* W1,Tensor* b1,Tensor* W2,Tensor* b2,
                                         Tensor* W3,Tensor* b3,float lr) {
    Tensor* params[]{W1,b1,W2,b2,W3,b3};
    ct::kernels::simd::sgd_fused_update(params,6,lr);
}
