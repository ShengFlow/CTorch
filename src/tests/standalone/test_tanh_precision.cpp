#include "Tensor.h"
#include "AutoGrad.h"
#include "C3/C3Cleanup.h"
#include "C3/C3RuntimeStats.h"
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <thread>
#include <stdexcept>
#include <limits>
#include <cmath>
#include <bit>
static size_t hits(){return ct::c3::runtime::snapshot().region_dispatches;}
static void check(float x,float got) {
    const double expected=std::tanh(double(x));
    const bool ok=std::isnan(x)?std::isnan(got):x==0.f?
        (got==0.f && std::signbit(got)==std::signbit(x)):
        std::isfinite(got) && std::abs(expected-got)<=1.e-6 &&
        (std::abs(x)>.125f || std::abs(double(got)/expected-1.)<=2.e-6);
    if(!ok) {
        std::fprintf(stderr,"x=%a got=%a wanted=%.12g\n",x,got,expected);
        throw std::runtime_error("tanh precision");
    }
}
int main() {
    ct::c3::ProcessSession session;
    AutoGrad::EnableGrad=false;
    constexpr size_t r=23,d=149;
    Tensor x(ShapeTag{},{r,d}),scale(ShapeTag{},{r,d}),bias(ShapeTag{},{r,d});
    for(size_t i=0;i<r*d;++i){
        x.data_write<float>()[i]=.125f;scale.data_write<float>()[i]=1.f;
        bias.data_write<float>()[i]=std::bit_cast<float>(uint32_t((i%2)<<31));
    }
    Tensor eye(ShapeTag{},{d,d}),b(ShapeTag{},{d});
    for(size_t j=0;j<d;++j)eye.data_write<float>()[j*d+j]=1.f;
    for(int pattern=0;pattern<3;++pattern) {
        auto run=[&](){
            if(pattern==0)return (x*1.f+-0.f).tanh();
            if(pattern==1)return (x*scale+bias).tanh();
            return (x.matmul(eye)+b.broadcast_to({r,d})).tanh();
        };
        for(size_t i=0;i<r*d;++i)x.data_write<float>()[i]=.125f;
        auto count=hits();
        const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(15);
        while(hits()<count+4 && std::chrono::steady_clock::now()<end){
            auto y=run();(void)y.data_read<float>()[0];std::this_thread::yield();
        }
        if(hits()<count+4)throw std::runtime_error("missing compiled path");
        for(size_t i=0;i<r*d;++i) {
            float v=std::ldexp((i%2?-1.f:1.f)*(1.f+(i%31)*.03125f),int(i%64)-48);
            if(i%53==0)v=0.f;
            if(i%53==1)v=-0.f;
            if(pattern<2 && i%53==2)v=std::numeric_limits<float>::quiet_NaN();
            if(pattern<2 && i%53==3)v=i%2?-INFINITY:INFINITY;
            x.data_write<float>()[i]=v;
        }
        count=hits();
        auto y=run();
        const auto* out=y.data_read<float>();
        if(hits()==count)throw std::runtime_error("probe replayed");
        for(size_t i=0;i<r*d;++i) {
            const float v=x.data_read<float>()[i];
            check(pattern==0?v+-0.f:pattern==1?v+bias.data_read<float>()[i]:v+0.f,out[i]);
        }
    }
    std::puts("PASS compiled scalar, dense, matmul epilogue, tail and nonfinite tanh");
}
