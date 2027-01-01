#include "StableReduce.h"
#include "C3/HostReduction.h"
#include <exception>
#include <algorithm>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// This translation unit is compiled without fast-math. Rounding and infinity
// checks below must survive optimization, including LTO.
namespace ctorch::kernels::cpu {
namespace {
using Word = std::uint64_t;

// Finite IEEE inputs are integer multiples of the smallest subnormal. A
// fixed-size unsigned accumulator per sign covers the largest exponent plus
// a full size_t worth of carry. Used for ill-conditioned sums and binary64.
template<size_t L> struct Magnitude {
    Word word[L]{};

    void add(Word significand, unsigned shift) {
        unsigned i = shift / 64, offset = shift % 64;
        Word lo = significand << offset;
        Word hi = offset ? significand >> (64-offset) : 0;
        word[i] += lo;
        hi += word[i] < lo;
        while (hi) {
            ++i;
            word[i] += hi;
            hi = word[i] < hi;
        }
    }
    bool less(const Magnitude& other) const {
        for (size_t i=L; i--;)
            if (word[i]!=other.word[i]) return word[i]<other.word[i];
        return false;
    }
    void subtract(const Magnitude& other) {
        Word borrow=0;
        for (size_t i=0;i<L;++i) {
            Word diff=word[i]-other.word[i];
            Word next=(word[i]<other.word[i]) || (diff<borrow);
            word[i]=diff-borrow;
            borrow=next;
        }
    }
    Word divide(Word n) {
        if (n==1) return 0;
        Word rem=0;
        for (size_t i=L;i--;) {
#if defined(__SIZEOF_INT128__)
            __uint128_t x=(__uint128_t(rem)<<64) | word[i];
            word[i]=Word(x/n);
            rem=Word(x%n);
#else
            Word q=0;
            for (unsigned j=64;j--;) {
                bool carry=rem>>63;
                rem=(rem<<1) | ((word[i]>>j)&1);
                if (carry || rem>=n) { rem-=n; q|=Word(1)<<j; }
            }
            word[i]=q;
#endif
        }
        return rem;
    }
    Word extract(unsigned bit) const {
        unsigned i=bit/64, off=bit%64;
        Word v=word[i]>>off;
        if (off && i+1<L) v |= word[i+1]<<(64-off);
        return v;
    }
    bool anyBelow(unsigned bit) const {
        for (unsigned i=0;i<bit/64;++i) if (word[i]) return true;
        return (word[bit/64]&((Word(1)<<(bit%64))-1))!=0;
    }
};

template<typename T,class Read> T exactRead(size_t n, Word divisor,const Read& read) {
    using U=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
    static_assert(std::numeric_limits<T>::is_iec559 && sizeof(size_t)<=8);
    constexpr unsigned frac=std::numeric_limits<T>::digits-1;
    constexpr U sign=U(1)<<(sizeof(T)*8-1);
    constexpr U hidden=U(1)<<frac;
    constexpr U infinity=sign-hidden;
    constexpr unsigned maxExp=infinity>>frac;
    constexpr size_t limbs=(maxExp-1+frac+64+63)/64;
    Magnitude<limbs> pos, neg;
    unsigned infinities=0;
    for (size_t j=0;j<n;++j) {
        U bits=std::bit_cast<U>(read(j));
        unsigned exp=(bits & infinity)>>frac;
        U mantissa=bits & (hidden-1);
        if (exp==maxExp) {
            if (mantissa) return std::numeric_limits<T>::quiet_NaN();
            infinities|=(bits&sign)?2:1;
        } else if (exp || mantissa) {
            auto& bucket=(bits&sign)?neg:pos;
            bucket.add(exp?mantissa|hidden:mantissa,exp?exp-1:0);
        }
    }
    if (infinities==3) return std::numeric_limits<T>::quiet_NaN();
    if (infinities) return std::bit_cast<T>(U(infinity | (infinities==2?sign:0)));

    const bool negative=pos.less(neg);
    auto& mag=negative?neg:pos;
    mag.subtract(negative?pos:neg);
    Word rem=mag.divide(divisor);
    unsigned top=0;
    for (size_t i=limbs;i--;) if (mag.word[i]) {
        top=unsigned(i*64)+63-std::countl_zero(mag.word[i]);
        break;
    }
    const unsigned shift=top>frac?top-frac:0;
    if (shift>=maxExp-1) return std::bit_cast<T>(U(infinity|(negative?sign:0)));
    // Divide before the only rounding. Include the remainder in the sticky bit
    // and round ties to even, including subnormals and the last finite binade.
    Word sig=mag.extract(shift);
    bool up=shift ? ((mag.extract(shift-1)&1) && (rem || (sig&1) || mag.anyBelow(shift-1)))
                  : (rem>divisor-rem || (rem==divisor-rem && (sig&1)));
    U bits=U(sig+up)+(U(shift)<<frac);
    return std::bit_cast<T>(U(bits | (negative?sign:0)));
}

template<typename T> T exact(const T* p, size_t n, size_t step, bool mean) {
    return exactRead<T>(n,mean?n:1,[&](size_t j){return p[j*step];});
}

// If the entire error interval rounds to one binary32 value, this is also
// the correctly rounded result of the exact sum (or exact sum divided by n).
template<class Fallback>
inline float certify(size_t n,bool mean,double total,std::uint32_t magnitude,
                     size_t depth,const Fallback& fallback) {
    if (magnitude==0) return 0.f;
    const float maxAbs=std::bit_cast<float>(magnitude>>1);
    double value=mean?total/double(n):total;
    double a=std::abs(value);
    if (!std::isfinite(a) || a>=std::numeric_limits<float>::max() ||
        a<std::numeric_limits<float>::min() || depth>=(Word(1)<<50))
        return fallback();
    float rounded=float(a);
    auto bits=std::bit_cast<std::uint32_t>(rounded);
    double prev=std::bit_cast<float>(bits-1),next=std::bit_cast<float>(bits+1);
    // For at most depth additions, gamma_depth <= 2*depth*u, u=2^-53.
    // Sum of magnitudes <= n*maxAbs. Include conversion and division error.
    // Allow for subnormal inputs even on hosts which flush them to zero.
    double bound=((double(depth)+4)*0x1p-51*maxAbs + std::numeric_limits<float>::min())
                 * (mean?1.:double(n));
    double dist=std::min(a-(prev+rounded)*0.5,(next+rounded)*0.5-a);
    if (dist>bound) return float(value);
    return fallback();
}

// All finite normal binary32 terms are multiples of 2^(minExp-127-23).
// In these units the sum of absolute integer significands is strictly below
// 2^(24+maxExp-minExp+ceil(log2(n))). If this fits the 53-bit significand,
// *every* partial binary64 sum is exact, including severe cancellation and
// halfway cases. A power-of-two mean is also exactly representable in double.
// A conservative minimum from adjacent columns can only reject this proof.
inline float finish(const float* input,size_t n,size_t stride,bool mean,
                    double total,std::uint32_t magnitude,std::uint32_t low) {
    const auto hiExp=magnitude>>24,loExp=low>>24;
    if (loExp && hiExp<255 && loExp<=hiExp && hiExp-loExp+std::bit_width(n-1)<=29 &&
        (!mean || std::has_single_bit(n))) {
        if(total==0.)return 0.f;
        const double v=mean?total/double(n):total;
        if(std::abs(v)>=std::numeric_limits<float>::min() &&
           std::abs(v)<=std::numeric_limits<float>::max())return float(v);
    }
    return certify(n,mean,total,magnitude,n,[&]{return exact(input,n,stride,mean);});
}
struct Raw {
    const float* p;
    float at(size_t i) const {return p[i];}
#if defined(__aarch64__)
    float32x4_t four(size_t i) const {return vld1q_f32(p+i);}
#endif
};
template<class Reader> inline float readLine(const Reader& source,size_t n,bool mean) {
    // Independent lane sums, reduced in fixed-size blocks. Merge blocks in
    // a binary tree so the rounding bound grows only logarithmically with n.
    constexpr size_t block=512;
    double levels[sizeof(size_t)*8];
    size_t count=0;
    std::uint32_t maxMag=0;
    for (size_t base=0;base<n;) {
        size_t end=base+std::min(n-base,block),j=base;
        double subtotal=0;
#if defined(__aarch64__)
        float64x2_t a[8]{};
        uint32x4_t mx[4]{};
        for (;j+16<=end;j+=16) {
            for (unsigned r=0;r<4;++r) {
                float32x4_t x=source.four(j+4*r);
                mx[r]=vmaxq_u32(mx[r],vshlq_n_u32(vreinterpretq_u32_f32(x),1));
                a[2*r]=vaddq_f64(a[2*r],vcvt_f64_f32(vget_low_f32(x)));
                a[2*r+1]=vaddq_f64(a[2*r+1],vcvt_high_f64_f32(x));
            }
        }
        maxMag=std::max(maxMag,vmaxvq_u32(vmaxq_u32(vmaxq_u32(mx[0],mx[1]),vmaxq_u32(mx[2],mx[3]))));
        for (unsigned step=4;step;step/=2)
            for (unsigned r=0;r<step;++r) a[r]=vaddq_f64(a[r],a[r+step]);
        subtotal=vaddvq_f64(a[0]);
#else
        double a[16]{};
        for (;j+16<=end;j+=16)
            for (unsigned r=0;r<16;++r) {
                a[r]+=source.at(j+r);
                maxMag=std::max(maxMag,std::bit_cast<std::uint32_t>(source.at(j+r))<<1);
            }
        for (double x:a) subtotal+=x;
#endif
        for (;j<end;++j) {
            subtotal+=source.at(j);
            maxMag=std::max(maxMag,std::bit_cast<std::uint32_t>(source.at(j))<<1);
        }
        size_t slot=0;
        for (size_t bits=count;bits&1;bits>>=1) subtotal+=levels[slot++];
        levels[slot]=subtotal;
        ++count;
        base=end;
    }
    double total=0;
    for (size_t bits=count,slot=0;bits;bits>>=1,++slot) if (bits&1) total+=levels[slot];
    return certify(n,mean,total,maxMag,64+2*std::bit_width(count),[&]{
        return exactRead<float>(n,mean?n:1,[&](size_t i) {return source.at(i);});
    });
}
// dL/dx = upstream / integer length, rounded once. Converting long axes
// to float or multiplying by an already rounded reciprocal can lose one ulp.
template<class T> T divideGradient(T g, size_t length) {
    using U=std::conditional_t<sizeof(T)==4,std::uint32_t,std::uint64_t>;
    if (length==1 || U(std::bit_cast<U>(g)<<1)==0) return g;
    if (length<=(Word{1}<<std::numeric_limits<T>::digits)) {
        const T q=g/static_cast<T>(length);
        if (std::abs(q)>=std::numeric_limits<T>::min()) return q;
    }
    return exactRead<T>(1,length,[g](size_t){return g;});
}
} // namespace

float exactDotF32(const float* a,size_t stepA,const float* b,size_t stepB,size_t n) {
    // Each finite product is a signed integer multiple of 2^-298. At
    // most 2 * 277 bits per product and 64 carry bits fit into 10 limbs.
    static_assert(sizeof(size_t)<=8);
    constexpr std::uint32_t sign=1u<<31, inf=0x7f800000u, hidden=1u<<23;
    Magnitude<10> pos,neg;
    unsigned infinities=0;
    for(size_t i=0;i<n;++i) {
        const auto u=std::bit_cast<std::uint32_t>(a[i*stepA]);
        const auto v=std::bit_cast<std::uint32_t>(b[i*stepB]);
        const auto x=u&~sign,y=v&~sign;
        const bool negative=((u^v)&sign)!=0;
        if(x>=inf || y>=inf) {
            if(x>inf || y>inf || !x || !y) return std::numeric_limits<float>::quiet_NaN();
            infinities |= negative?2:1;
        } else if(x && y) {
            const unsigned ex=x>>23,ey=y>>23;
            const Word mx=(x&(hidden-1))|(ex?hidden:0);
            const Word my=(y&(hidden-1))|(ey?hidden:0);
            (negative?neg:pos).add(mx*my,(ex?ex-1:0)+(ey?ey-1:0));
        }
    }
    if(infinities==3) return std::numeric_limits<float>::quiet_NaN();
    if(infinities) return std::bit_cast<float>(inf|(infinities==2?sign:0));
    const bool negative=pos.less(neg);
    auto& mag=negative?neg:pos;
    mag.subtract(negative?pos:neg);
    const auto signBit=negative?sign:0u;
    unsigned top=0;
    for(size_t i=10;i--;) if(mag.word[i]){
        top=unsigned(i*64)+63-std::countl_zero(mag.word[i]);
        break;
    }
    if(top>425) return std::bit_cast<float>(inf|signBit);
    const unsigned shift=top>172?top-23:149;
    const auto sig=static_cast<std::uint32_t>(mag.extract(shift));
    const bool up=(mag.extract(shift-1)&1) && ((sig&1) || mag.anyBelow(shift-1));
    const std::uint32_t bits=((shift-149)<<23)+sig+up;
    return std::bit_cast<float>(signBit|bits);
}

float meanGradient(float g,size_t length) { return divideGradient(g,length); }
double meanGradient(double g,size_t length) { return divideGradient(g,length); }

#if defined(__aarch64__)
namespace {
// A 32-column tile fits in registers. The same routine is used to resume
// a panel without changing the order or precision of any addition.
template<unsigned tile,bool resume>
inline void columnTile(const float* p,size_t length,size_t inner,
                       double* sums,std::uint32_t* high,std::uint32_t& low) {
    float64x2_t v[tile/2]{};
    uint32x4_t mx[tile/4]{};
    uint32x4_t minima[2]{vdupq_n_u32(low),vdupq_n_u32(low)};
    if constexpr(resume) {
        for(unsigned r=0;r<tile/4;++r) {
            v[2*r]=vld1q_f64(sums+4*r);v[2*r+1]=vld1q_f64(sums+4*r+2);
            mx[r]=vld1q_u32(high+4*r);
        }
    }
    for(size_t j=0;j<length;++j) {
        auto* line=p+j*inner;
        for(unsigned r=0;r<tile/4;++r) {
            const auto x=vld1q_f32(line+4*r);
            auto bits=vshlq_n_u32(vreinterpretq_u32_f32(x),1);
            mx[r]=vmaxq_u32(mx[r],bits);
            minima[r%2]=vminq_u32(minima[r%2],bits);
            v[2*r]=vaddq_f64(v[2*r],vcvt_f64_f32(vget_low_f32(x)));
            v[2*r+1]=vaddq_f64(v[2*r+1],vcvt_high_f64_f32(x));
        }
    }
    low=vminvq_u32(vminq_u32(minima[0],minima[1]));
    for(unsigned r=0;r<tile/4;++r) {
        vst1q_f64(sums+4*r,v[2*r]);vst1q_f64(sums+4*r+2,v[2*r+1]);
        vst1q_u32(high+4*r,mx[r]);
    }
}

// Restrict cache blocking and its larger stack frame to wide matrices.
// Leave any partial group to the regular tail path.
[[gnu::noinline]] size_t blockedColumns(const float* p,size_t length,size_t inner,float* out,bool mean) {
    constexpr size_t width=1024,rows=64,tile=32;
    const size_t end=inner/tile*tile;
    for(size_t col=0;col<end;col+=width) {
        const size_t n=std::min(width,end-col);
        alignas(64) double sum[width];
        alignas(64) std::uint32_t hi[width],lo[width/tile];
        std::fill_n(sum,n,0.);
        std::fill_n(hi,n,0u);
        std::fill_n(lo,n/tile,UINT32_MAX);
        for(size_t j=0;j<length;j+=rows) {
            const auto count=std::min(rows,length-j);
            for(size_t k=0;k<n;k+=tile)
                columnTile<tile,true>(p+j*inner+col+k,count,inner,sum+k,hi+k,lo[k/tile]);
        }
        for(size_t k=0;k<n;++k)
            out[col+k]=finish(p+col+k,length,inner,mean,sum[k],hi[k],lo[k/tile]);
    }
    return end;
}
} // namespace
#endif

void reduce(const float* input,size_t outer,size_t length,size_t inner,float* output,bool mean) {
    if (inner==1) {
        for (size_t i=0;i<outer;++i) output[i]=readLine(Raw{input+i*length},length,mean);
        return;
    }
    // Small register-resident column groups avoid reloading a wide
    // accumulator from the stack on every row. Handle tails without overread.
    constexpr size_t tile=32;
    for (size_t i=0;i<outer;++i) {
        auto* p=input+i*length*inner;
        size_t k=0;
#if defined(__aarch64__)
        if(length>=512 && inner>=512 && length*inner>=4*1024*1024)
            k=blockedColumns(p,length,inner,output+i*inner,mean);
#endif
        for (;k+tile<=inner;k+=tile) {
            double sums[tile]{};
            std::uint32_t bounds[tile]{},low=UINT32_MAX;
#if defined(__aarch64__)
            columnTile<tile,false>(p+k,length,inner,sums,bounds,low);
#else
            for (size_t j=0;j<length;++j) {
                auto* x=p+j*inner+k;
                for (size_t c=0;c<tile;++c) {
                    sums[c]+=x[c];
                    auto bits=std::bit_cast<std::uint32_t>(x[c])<<1;
                    bounds[c]=std::max(bounds[c],bits);
                    low=std::min(low,bits);
                }
            }
#endif
            for (size_t c=0;c<tile;++c)
                output[i*inner+k+c]=finish(p+k+c,length,inner,mean,sums[c],bounds[c],low);
        }
        if(k==inner)continue;
#if defined(__aarch64__)
        for(;k+8<=inner;k+=8) {
            double sums[8];
            std::uint32_t bounds[8],low=UINT32_MAX;
            columnTile<8,false>(p+k,length,inner,sums,bounds,low);
            for(size_t c=0;c<8;++c)
                output[i*inner+k+c]=finish(p+k+c,length,inner,mean,sums[c],bounds[c],low);
        }
#endif
        if (k==inner) continue;
        double sums[tile]{};
        std::uint32_t bounds[tile]{},low=UINT32_MAX;
        for (size_t j=0;j<length;++j)
            for (size_t c=0;c<inner-k;++c) {
                float x=p[j*inner+k+c];
                sums[c]+=x;
                auto bits=std::bit_cast<std::uint32_t>(x)<<1;
                bounds[c]=std::max(bounds[c],bits);
                low=std::min(low,bits);
            }
        for (size_t c=0;c<inner-k;++c)
            output[i*inner+k+c]=finish(p+k+c,length,inner,mean,sums[c],bounds[c],low);
    }
}

void reduce(const double* input,size_t outer,size_t length,size_t inner,double* output,bool mean) {
    for (size_t i=0;i<outer;++i)
        for (size_t k=0;k<inner;++k)
            output[i*inner+k]=exact(input+i*inner*length+k,length,inner,mean);
}
namespace {
template<unsigned code> struct Expression {
    const float *x,*y,*z;
    bool scalarY,scalarZ;
    float at(size_t i) const {
        float t=x[i];
        if constexpr ((code&3)==1) t=t*y[scalarY?0:i];
        if constexpr ((code&3)==2) t=t+y[scalarY?0:i];
        if constexpr ((code>>2)==1) t=t*z[scalarZ?0:i];
        if constexpr ((code>>2)==2) t=t+z[scalarZ?0:i];
        return t;
    }
#if defined(__aarch64__)
    float32x4_t four(size_t i) const {
        auto t=vld1q_f32(x+i);
        auto load=[](const float* p,bool scalar,size_t j){
            return scalar ? vdupq_n_f32(*p) : vld1q_f32(p+j);
        };
        if constexpr ((code&3)==1) t=vmulq_f32(t,load(y,scalarY,i));
        if constexpr ((code&3)==2) t=vaddq_f32(t,load(y,scalarY,i));
        if constexpr ((code>>2)==1) t=vmulq_f32(t,load(z,scalarZ,i));
        if constexpr ((code>>2)==2) t=vaddq_f32(t,load(z,scalarZ,i));
        return t;
    }
#endif
};
template<unsigned code> void rows(const float* a,const float* b,const float* c,
                                    float* output,size_t m,size_t n,unsigned mb,unsigned mc) {
    for(size_t r=0;r<m;++r) {
        Expression<code> expression{a+r*n,b+(mb==2?r*n:0),c+(mc==2?r*n:0),!mb,!mc};
        output[r]=readLine(expression,n,false);
    }
}
}
} // namespace ctorch::kernels::cpu

extern "C" void ct_c3_sum_f32_v1(const float* a,const float* b,const float* c,
                                  float* output,std::uint64_t outer,
                                  std::uint64_t length,std::uint64_t inner,
                                  std::uint64_t code,std::uint64_t modeB,
                                  std::uint64_t modeC) {
    using namespace ctorch::kernels::cpu;
    if(!outer || !inner) return;
    if(!length) {std::fill_n(output,outer*inner,0.f);return;}
    switch(code) {
    case 0:return reduce(a,outer,length,inner,output,false);
    case 1:return rows<1>(a,b,c,output,outer,length,modeB,modeC);
    case 2:return rows<2>(a,b,c,output,outer,length,modeB,modeC);
    case 5:return rows<5>(a,b,c,output,outer,length,modeB,modeC);
    case 6:return rows<6>(a,b,c,output,outer,length,modeB,modeC);
    case 9:return rows<9>(a,b,c,output,outer,length,modeB,modeC);
    case 10:return rows<10>(a,b,c,output,outer,length,modeB,modeC);
    default:std::terminate(); // Illegal lowering, never a silent numerical result.
    }
}
