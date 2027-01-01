#if defined(__APPLE__) && defined(CT_FP32_TRAIN_GEMM)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include "TrainingGemm.h"
#include "../CPU/StableReduce.h"
#include <algorithm>
#include <bit>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// Strict floating-point compilation is required for the error test. The
// independent exact dot lives with the integer accumulator in StableReduce.
namespace ctorch::kernels::cpu {
namespace {
using U = std::uint32_t;
constexpr U infinity = 0x7f800000u;
constexpr size_t budget = 4*1024*1024;
template<class T> T* workspace(size_t count,std::vector<T>& spill) {
    thread_local std::vector<T> cache;
    auto& tmp=count<=budget/sizeof(T)?cache:spill;
    if(tmp.capacity()<count)std::vector<T>(count).swap(tmp);
    tmp.resize(count);
    return tmp.data();
}

struct Range {
    U hi=0, lo=0;
    bool unusual() const {
        // Include subnormals (even when the process uses flush-to-zero),
        // infinities, NaNs and operands spanning more than 24 exponent steps.
        return hi>=infinity || (lo && (lo<0x800000u || (hi>>23)>(lo>>23)+24));
    }
};
Range range(const float* p,size_t count) {
    U hi=0,low=UINT32_MAX;
    for(size_t i=0;i<count;++i) {
        const U mag=std::bit_cast<U>(p[i])&0x7fffffffu;
        hi=std::max(hi,mag);
        low=std::min(low,mag-1); // zero is not a lower bound on nonzero terms
    }
    return {hi,low+1};
}

// Convert exactly even if FPCR flushes subnormal operands. The resulting
// binary64 value is always normal for a nonzero finite FP32 input.
inline double widen(float a) {
    const auto bits=std::bit_cast<U>(a);
    const auto mag=bits&0x7fffffffu;
    if(mag>=0x800000u)return static_cast<double>(a);
    const double v=double(mag)*0x1p-149;
    return (bits>>31)?-v:v;
}

struct Product {
    const float *a,*b;
    float *out;
    size_t m,k,n;
    bool ta,tb;
    int lda,ldb;
    float exact(size_t i,size_t j) const {
        return exactDotF32(a+(ta?i:i*lda),ta?lda:1,b+(tb?j*ldb:j),tb?1:ldb,k);
    }
    void certified(double maxProduct) const {
        // A finite FP32 product is exact in FP64. For a conventional
        // double dot the absolute error is bounded by gamma_k * k * maxProduct.
        // Compare to both adjacent rounding midpoints. Never certify a tie,
        // a nonfinite result, a subnormal, or a possible FP32 overflow.
        // Bound sum |a_l*b_l| also by ||a||2 * ||b||2. The FP32 squares
        // are exact in double, and finite nonzero FP32 inputs and their
        // norms remain in the normal range. For k <= INT_MAX the relative
        // error of each nonnegative sum is <= gamma_k < 2.39e-7.
        // Four units of roundoff per term cover the two norm estimates,
        // the product and the error in a conventional binary64 dot.
        const double factor=(double(k)+2)*0x1p-51;
        const double global=factor*double(k)*maxProduct;
        std::array<double,256> rowNorm,colNorm;
        constexpr float high=std::numeric_limits<float>::max();
        constexpr float low=std::numeric_limits<float>::min();
        // Bounded packed panels; a single very long row may use transient space.
        const size_t block=std::min<size_t>(256,std::max<size_t>(1,budget/sizeof(double)/(2*k+256)));
        const size_t mb=std::min(m,block),nb=std::min(n,block);
        std::vector<double> spill;
        auto* x=workspace(mb*k+k*nb+mb*nb,spill);
        auto* y=x+mb*k;
        auto* z=y+k*nb;
        for(size_t i=0;i<m;i+=mb) {
            const size_t mm=std::min(m-i,mb);
            for(size_t r=0;r<mm;++r) {
                if(!ta)std::transform(a+(i+r)*lda,a+(i+r)*lda+k,x+r*k,widen);
                else for(size_t l=0;l<k;++l)x[r*k+l]=widen(a[i+r+l*lda]);
            }
            for(size_t r=0;r<mm;++r) {
                double sq=0.;
                for(size_t l=0;l<k;++l)sq+=x[r*k+l]*x[r*k+l];
                rowNorm[r]=std::sqrt(sq)*factor;
            }
            for(size_t j=0;j<n;j+=nb) {
                const size_t nn=std::min(n-j,nb);
                for(size_t l=0;l<k;++l) {
                    if(!tb)std::transform(b+l*ldb+j,b+l*ldb+j+nn,y+l*nn,widen);
                    else for(size_t c=0;c<nn;++c)y[l*nn+c]=widen(b[(j+c)*ldb+l]);
                }
                std::fill_n(colNorm.begin(),nn,0.);
                for(size_t l=0;l<k;++l)
                    for(size_t c=0;c<nn;++c)colNorm[c]+=y[l*nn+c]*y[l*nn+c];
                for(size_t c=0;c<nn;++c)colNorm[c]=std::sqrt(colNorm[c]);
                cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,mm,nn,k,
                            1.,x,k,y,nn,0.,z,nn);
                for(size_t r=0;r<mm;++r)for(size_t c=0;c<nn;++c) {
                    const double value=z[r*nn+c],v=std::abs(value);
                    auto& dst=out[(i+r)*n+j+c];
                    if(rowNorm[r]==0. || colNorm[c]==0.) {dst=0.f;continue;}
                    if(v>=low && v<high) {
                        const double bound=std::min(global,rowNorm[r]*colNorm[c]);
                        const float f=static_cast<float>(v);
                        const auto bits=std::bit_cast<U>(f);
                        const double prev=std::bit_cast<float>(bits-1),next=std::bit_cast<float>(bits+1);
                        const double dist=std::min(v-(prev+f)*.5,(next+f)*.5-v);
                        if(dist>bound && f<high && f>low) {dst=static_cast<float>(value);continue;}
                    }
                    dst=exact(i+r,j+c);
                }
            }
        }
    }
};
} // namespace

void trainingGemm(const float* a,const float* b,float* out,
                  size_t m,size_t k,size_t n,bool ta,bool tb,int lda,int ldb) {
    const auto ax=ta?CblasTrans:CblasNoTrans;
    const auto bx=tb?CblasTrans:CblasNoTrans;
#if CT_FP32_TRAIN_GEMM == 3 || CT_FP32_TRAIN_GEMM == 65
    const Product p{a,b,out,m,k,n,ta,tb,lda,ldb};
    const Range x=range(a,m*k),y=range(b,k*n);
    // A nonfinite operand must not be hidden by a BLAS shortcut.
    if(x.hi>=infinity || y.hi>=infinity) {
        for(size_t i=0;i<m;++i)for(size_t j=0;j<n;++j)out[i*n+j]=p.exact(i,j);
        return;
    }
    const double scale=widen(std::bit_cast<float>(x.hi))*widen(std::bit_cast<float>(y.hi));
    if(!x.hi || !y.hi) {std::fill_n(out,m*n,0.f);return;}
#if CT_FP32_TRAIN_GEMM == 65
    return p.certified(scale);
#else
    if(x.unusual() || y.unusual() || scale*k>=0.5*std::numeric_limits<float>::max() ||
       double(std::bit_cast<float>(x.lo))*std::bit_cast<float>(y.lo)<std::numeric_limits<float>::min())
        return p.certified(scale);
    // Re-evaluate severely cancelled outputs. This heuristic is not a
    // correct-rounding guarantee. EXACT uses the interval test for every dot.
    const U nearZero=std::bit_cast<U>(static_cast<float>(scale*0x1p-18));
#endif
#endif
#if CT_FP32_TRAIN_GEMM == 2 || CT_FP32_TRAIN_GEMM == 3
    const auto half=k/2;
    const size_t rows=std::min(m,std::max<size_t>(1,budget/sizeof(float)/n));
    std::vector<float> spill;
    auto* scratch=workspace(rows*n,spill);
    for(size_t base=0;base<m;base+=rows) {
        const size_t r=std::min(rows,m-base);
        auto* dst=out+base*n;
        auto* left=a+(ta?base:base*lda);
        cblas_sgemm(CblasRowMajor,ax,bx,r,n,half,1.f,left,lda,b,ldb,0.f,dst,n);
        cblas_sgemm(CblasRowMajor,ax,bx,r,n,k-half,1.f,left+(ta?half*lda:half),lda,
                    b+(tb?half:half*ldb),ldb,0.f,scratch,n);
        U closest=UINT32_MAX;
        for(size_t t=0;t<r*n;++t) {
            dst[t]+=scratch[t];
#if CT_FP32_TRAIN_GEMM == 3
            closest=std::min(closest,std::bit_cast<U>(dst[t])&0x7fffffffu);
#endif
        }
#if CT_FP32_TRAIN_GEMM == 3
        if(closest<=nearZero)for(size_t t=0;t<r*n;++t)
            if((std::bit_cast<U>(dst[t])&0x7fffffffu)<=nearZero)dst[t]=p.exact(base+t/n,t%n);
#endif
    }
#elif CT_FP32_TRAIN_GEMM == 64
    std::vector<double> spill;
    auto* x=workspace(m*k+k*n+m*n,spill);
    auto* y=x+m*k;
    auto* z=y+k*n;
    std::copy_n(a,m*k,x);std::copy_n(b,k*n,y);
    cblas_dgemm(CblasRowMajor,ax,bx,m,n,k,1.,x,lda,y,ldb,0.,z,n);
    std::copy_n(z,m*n,out);
#elif CT_FP32_TRAIN_GEMM != 65
#error Unsupported CT_FP32_TRAIN_GEMM
#endif
}
} // namespace ctorch::kernels::cpu
#endif
