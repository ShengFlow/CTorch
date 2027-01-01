#include "AutoGrad.h"
#include "Tensor.h"
#include <cstdio>
#include <stdexcept>
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static Tensor matrix(size_t r,size_t c,bool t,int s) {
    Tensor raw(ShapeTag{},{t?c:r,t?r:c});
    for(size_t i=0;i<raw.numel();++i)
        raw.data_write<float>()[i]=float(int((i*17+s)%31)-15)/32.f;
    Tensor out=t?raw.transpose(0,1):std::move(raw);
    out.requires_grad(true);
    return out;
}
static void one(size_t m,size_t k,size_t n,bool ta,bool tb) {
    auto a=matrix(m,k,ta,5),b=matrix(k,n,tb,3);
    auto y=a.matmul(b);
    const auto* ap=a.data_read<float>();const auto* bp=b.data_read<float>();
    auto x=[&](size_t i,size_t j){return ap[ta?j*m+i:i*k+j];};
    auto w=[&](size_t i,size_t j){return bp[tb?j*k+i:i*n+j];};
    auto* out=y.data_read<float>();
    check(y.sizes()==ctorch::TensorAxis{m,n},"matrix shape");
    // Dyadic inputs ensure exact products and sums in all three modes.
    for(size_t i=0;i<m;++i)for(size_t j=0;j<n;++j){
        double ref=0.;
        for(size_t h=0;h<k;++h)ref+=double(x(i,h))*w(h,j);
        check(ref==out[i*n+j],"matrix value");
    }
    auto loss=y.sum();
    AutoGrad::backward(loss.getRelatedNode(),false);
    auto ga=a.grad().contiguous(),gb=b.grad().contiguous();
    check(ga.sizes()==a.sizes() && gb.sizes()==b.sizes(),"gradient layout");
    const auto *pa=ga.data_read<float>(),*pb=gb.data_read<float>();
    for(size_t h=0;h<k;++h){
        double ra=0,rb=0;
        for(size_t j=0;j<n;++j)ra+=w(h,j);
        for(size_t i=0;i<m;++i)rb+=x(i,h);
        for(size_t i=0;i<m;++i)check(pa[i*k+h]==ra,"left gradient");
        for(size_t j=0;j<n;++j)check(pb[h*n+j]==rb,"right gradient");
    }
}
int main(){
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession session;
#endif
    AutoGrad::EnableGrad=true;
    for(bool ta:{false,true})for(bool tb:{false,true}) {
        one(5,1,9,ta,tb);one(11,65,13,ta,tb);one(33,128,27,ta,tb);
    }
    one(1075,3,1019,true,false);
    one(7,17,5,false,true);
    std::puts("PASS tracked matmul values and gradients, 14 cases");
}
