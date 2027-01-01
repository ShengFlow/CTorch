#include "../../kernels/CPU/StableReduce.h"
#include "kernels/SIMDMath.h"
#include "Tensor.h"
#include "AutoGrad.h"
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace ctorch::kernels::cpu;
static void require(bool value) {
    if(!value)throw std::runtime_error("precision regression");
}

static void tanhSpecialValues() {
    // Exercise mixed SIMD lanes and the scalar tail independently of C3.
    constexpr uint32_t inputs[] = {0x7fc00023u, 0x7f800000u, 0xff800000u, 0xffc00032u,
                                   0x7f7fffffu, 0xff7fffffu, 0x3e800000u, 0xbf800000u};
    float x[35], y[35];
    for (size_t offset = 0; offset < 8; ++offset) {
        for (size_t i = 0; i < 35; ++i)
            x[i] = std::bit_cast<float>(inputs[(i + offset) % 8]);
        ct::kernels::simd::vtanh(x, y, 35);
        for (size_t i = 0; i < 35; ++i) {
            if (std::isnan(x[i])) require(std::isnan(y[i]));
            else if (std::abs(x[i]) >= 10.f) require(y[i] == std::copysign(1.f, x[i]));
            else require(std::abs(y[i] - std::tanh(x[i])) < 1e-5f);
        }
    }
}

static void dot() {
    constexpr float huge=std::numeric_limits<float>::max();
    constexpr float small=std::numeric_limits<float>::denorm_min();
    constexpr float inf=std::numeric_limits<float>::infinity();
    const float a[]={huge,1,-huge,1,0x1p-24f,small,small,small,small};
    const float b[]={2,1,2,1,1,1,.5f,.5f,.5f};
    require(exactDotF32(a,1,b,1,3)==1);
    require(std::bit_cast<uint32_t>(exactDotF32(a+3,1,b+3,1,3))==0x3f800001);
    require(std::bit_cast<uint32_t>(exactDotF32(a+6,1,b+6,1,3))==2);
    require(exactDotF32(a,2,b,2,2)==0);
    const float c[]={inf,-inf},d[]={0.f,1.f};
    require(std::isnan(exactDotF32(c,1,d,1,2)));
    require(std::isnan(exactDotF32(c,1,b,1,2)));
#ifdef CT_CHECK_GUARDED_GEMM
    for(bool transpose:{false,true}) {
        Tensor x(ShapeTag{}, {3,3}), w(ShapeTag{},{3,3});
        for(size_t i=0;i<9;++i) {
            x.data_write<float>()[i]=a[i];
            w.data_write<float>()[i]=b[transpose?i:3*(i%3)+i/3];
        }
        auto y=transpose?w.transpose(0,1):w.shallow();
        x.requires_grad(true);
        auto z=x.matmul(y);
        for(size_t i=0;i<3;++i)for(size_t j=0;j<3;++j) {
            require(std::bit_cast<uint32_t>(z.data_read<float>()[3*i+j])==
                    std::bit_cast<uint32_t>(exactDotF32(a+3*i,1,b+3*j,1,3)));
        }
    }
#endif
}

static void scalarAdd() {
    Tensor whole(ShapeTag{},{22});
    for(size_t i=0;i<22;++i)whole.data_write<float>()[i]=float(i)*.25f;
    auto x=whole.slice(0,1,21).view({3,7});
    Tensor v(ShapeTag{},{1,1});v.data_write<float>()[0]=-.5f;
    auto left=v+x,right=x+v,transposed=x.transpose(0,1)+v;
    auto expanded=whole.slice(0,1,21)+v;
    require(left.sizes()==x.sizes() && right.sizes()==x.sizes());
    require(expanded.sizes().size()==2 && expanded.sizes()[0]==1 && expanded.sizes()[1]==21);
    for(unsigned i=0;i<21;++i) {
        const float expected=float(i+1)*.25f-.5f;
        require(left.data_read<float>()[i]==expected && right.data_read<float>()[i]==expected);
        require(transposed.data_read<float>()[(i%7)*3+i/7]==expected);
        require(expanded.data_read<float>()[i]==expected);
    }
    Tensor a(ShapeTag{},{5}),b(ShapeTag{},{1});
    for(size_t i=0;i<5;++i)a.data_write<float>()[i]=float(i)+.25f;
    a.requires_grad(true);b.requires_grad(true);
    auto loss=((a+b)+(b+a)).sum();
    AutoGrad::backward(loss.getRelatedNode(),false);
    require(b.grad_ptr() && b.grad_ptr()[0]==10 && a.grad_ptr());
    for(size_t i=0;i<5;++i)require(a.grad_ptr()[i]==2);
}
static void columns() {
    // Two full panels, an odd tail, block boundaries, two slices, with
    // nonfinite, cancellation, zero and ordinary columns next to each other.
    const size_t n=2057,k=2061;
    std::vector<float> x(n*k*2),out(2*k);
    for(size_t u=0;u<2;++u)for(size_t j=0;j<n;++j)for(size_t c=0;c<k;++c) {
        const float normal=float(int((c+u)%19)-9)*.125f;
        float& v=x[(u*n+j)*k+c];
        v=normal;
        if(c%37==0)v=j==0?1e28f:j+1==n?-1e28f:1.f;
        if(c%113==1 && j==64)v=std::numeric_limits<float>::infinity();
    }
    for(bool mean:{false,true}) {
        reduce(x.data(),2,n,k,out.data(),mean);
        for(size_t u=0;u<2;++u)for(size_t c=0;c<k;++c) {
            const double normal=(int((c+u)%19)-9)*.125;
            const double sum=c%37==0?n-2:normal*n;
            const float wanted=c%113==1?std::numeric_limits<float>::infinity():
                static_cast<float>(mean?sum/n:sum);
            require(out[u*k+c]==wanted);
        }
    }
}
int main() {
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession guard;
#endif
    AutoGrad::EnableGrad=true;
    tanhSpecialValues();dot();columns();scalarAdd();
    std::puts("PASS SIMD tanh, dot, blocked column reductions and scalar Add with gradient");
}
