// Transpose has the same shape as a dense operand in these examples. A shape
// test alone cannot distinguish them. Keep both the primal and all VJPs exact.
#include "AutoGrad.h"
#include "Tensor.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
static void equal(float observed,float expected,const char* where,size_t i) {
    if(observed!=expected) {
        std::fprintf(stderr,"FAIL %s[%zu] %.9g != %.9g\n",where,i,observed,expected);
        throw std::runtime_error(where);
    }
}
static float val(size_t p){return float(int(p%17)-8)/8.f;}
static float weight(size_t p){return float(1+p%7)/4.f;}
static void run(size_t n,bool slice,bool transpose,bool right) {
    const auto span=n+(slice?3:0),offset=size_t(slice);
    Tensor x(ShapeTag{},{n,span}),w(ShapeTag{},{n,n}),id(ShapeTag{},{n,n});
    for(size_t i=0;i<x.numel();++i)x.data_write<float>()[i]=val(i);
    for(size_t i=0;i<w.numel();++i) {
        w.data_write<float>()[i]=weight(i);
        id.data_write<float>()[i]=i/n==i%n?1.f:0.f;
    }
    x.requires_grad(true); w.requires_grad(true);
    auto a=x.slice(1,offset,n);
    auto t=transpose?a.transpose(0,1):std::move(a);
    auto y=right?w+t:t+w;
    auto z=right?w*t:t*w;
    auto h=t.relu();
    auto mm=right?id.matmul(t):t.matmul(id);
    auto score=((h+y+z+mm)*w).sum();
    AutoGrad::backward(score.getRelatedNode(),false);
    auto gx=x.grad().contiguous(),gw=w.grad().contiguous();
    if(gx.sizes()!=x.sizes()||gw.sizes()!=w.sizes())throw std::runtime_error("view grad shape");
    for(size_t i=0;i<n;++i)for(size_t j=0;j<span;++j) {
        const auto i0=i*span+j;
        if(j<offset||j>=offset+n){
            equal(gx.data_read<float>()[i0],0,"outside",i0);continue;
        }
        const size_t pos=transpose?(j-offset)*n+i:i*n+(j-offset);
        float u=val(i0),q=weight(pos),r=std::max(u,0.f);
        equal(y.data_read<float>()[pos],u+q,"add",pos);
        equal(z.data_read<float>()[pos],u*q,"mul",pos);
        equal(h.data_read<float>()[pos],r,"relu",pos);
        equal(mm.data_read<float>()[pos],u,"matmul",pos);
        equal(gx.data_read<float>()[i0],q*(float(u>0)+2.f+q),"grad x",i0);
        equal(gw.data_read<float>()[pos],r+(u+q)+u*q+u+(1+u)*q,"grad w",pos);
    }
}
int main() {
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession session;
#endif
    AutoGrad::EnableGrad=true;
    for(auto n:{7,32,37})for(bool slice:{false,true})for(bool t:{false,true})for(bool right:{false,true})
        run(n,slice,t,right);
    std::puts("PASS 24 dense, rectangular slice, transpose, left/right operands, full backward");
}
