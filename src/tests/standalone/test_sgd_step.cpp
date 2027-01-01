#include "optim/SGD.h"
#include "AutoGrad.h"
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace ct::optim;
namespace {
void check(bool ok,int line) {
    if(!ok)throw std::runtime_error("SGD regression line "+std::to_string(line));
}
#define REQUIRE(ok) check((ok),__LINE__)
template<class F> void rejects(F f) {
    try{f();}catch(const std::exception&){return;}
    throw std::runtime_error("SGD accepted an invalid step");
}
bool same(float a,float b){return std::bit_cast<uint32_t>(a)==std::bit_cast<uint32_t>(b);}
float reference(float p,float g,float lr,SgdArithmetic mode) {
    if(mode==SgdArithmetic::Fused)return std::fma(-lr,g,p);
    volatile float rounded=lr*g;
    return p-rounded;
}
void attach(Tensor& p) {
    p.setGrad(std::make_shared<Tensor>(ShapeTag{},p.sizes(),p.dtype(),p.device(),true));
}
Tensor unit(size_t n) {
    Tensor p(ShapeTag{},{n});attach(p);
    for(size_t i=0;i<n;++i){p.data_write<float>()[i]=1.f;p.grad_ptr()[i]=.5f;}
    return p;
}
void compare(size_t n,SgdArithmetic mode,bool clear,bool audit,unsigned seed) {
    auto p=unit(n);
    std::vector<float> post(n),grads(n);
    constexpr float lr=.128f;
    auto sample=[&seed](){seed=1664525u*seed+1013904223u;return float(int(seed>>9)-4194304)*0x1p-22f;};
    double norm=0,delta=0;
    for(size_t i=0;i<n;++i) {
        float x=sample(),g=sample();
        if(i%37==0){x=1;g=1e-12f;}
        if(i%43==1){x=-0.f;g=+0.f;}
        p.data_write<float>()[i]=x;p.grad_ptr()[i]=grads[i]=g;
        post[i]=reference(x,g,lr,mode);
        norm+=double(g)*g;delta+=std::abs(double(post[i])-x);
    }
    Tensor* ps[]={&p};
    SgdStats stats[1]{{-1,-1}};
    sgdStep(ps,lr,{mode,clear},audit?std::span<SgdStats>(stats):std::span<SgdStats>{});
    for(size_t i=0;i<n;++i) {
        REQUIRE(same(p.data_read<float>()[i],post[i]));
        REQUIRE(same(p.grad_ptr()[i],clear?0.f:grads[i]));
    }
    if(audit) {
        REQUIRE(std::abs(stats[0].grad_squared-norm)<=1e-11*norm);
        REQUIRE(std::abs(stats[0].abs_change-delta)<=1e-11*delta);
    } else REQUIRE(stats[0].grad_squared==-1 && stats[0].abs_change==-1);
}
void badInputs() {
    Tensor p=unit(13),q=unit(13),missing(ShapeTag{},{13});
    Tensor* ps[]={&p,&q};
    SgdStats stats[2]{{-1,-1},{-2,-2}};
    auto run=[&](float lr){sgdStep(ps,lr,{SgdArithmetic::Separate,true},stats);};
    constexpr float inf=std::numeric_limits<float>::infinity(),nan=std::numeric_limits<float>::quiet_NaN();
    for(float v:{-1.f,inf,nan})rejects([&]{run(v);});
    for(float v:{-inf,inf,nan}) {
        q.grad_ptr()[12]=v;rejects([&]{run(.125f);});q.grad_ptr()[12]=.5f;
        q.data_write<float>()[12]=v;rejects([&]{run(.125f);});q.data_write<float>()[12]=1;
    }
    constexpr float limit=std::numeric_limits<float>::max();
    q.grad_ptr()[12]=limit;rejects([&]{run(2);});
    q.data_write<float>()[12]=-limit;rejects([&]{sgdStep(ps,1,{SgdArithmetic::Fused,true},stats);});
    q.data_write<float>()[12]=1;q.grad_ptr()[12]=.5f;
    rejects([&]{sgdStep(ps,.25f,{},std::span<SgdStats>(stats,1));});
    rejects([&]{sgdStep(ps,1,{static_cast<SgdArithmetic>(7),false});});
    auto alias=p.shallow();attach(alias);
    Tensor trans=Tensor(ShapeTag{},{2,3}).transpose(0,1);attach(trans);
    Tensor dbl(ShapeTag{},{13},DType::kDouble);attach(dbl);
    Tensor wrong=unit(13);wrong.setGrad(std::make_shared<Tensor>(ShapeTag{},std::vector<size_t>{1,13}));
    Tensor crossed=unit(13);crossed.setGrad(std::make_shared<Tensor>(p.shallow()));
    Tensor* invalid[]={nullptr,&missing,&p,&alias,&trans,&dbl,&wrong,&crossed};
    for(auto v:invalid){ps[1]=v;rejects([&]{run(.125f);});}
    REQUIRE(stats[0].grad_squared==-1 && stats[1].abs_change==-2);
    for(size_t i=0;i<13;++i) {
        REQUIRE(p.data_read<float>()[i]==1 && p.grad_ptr()[i]==.5f);
        REQUIRE(q.data_read<float>()[i]==1 && q.grad_ptr()[i]==.5f);
    }
    ps[1]=&q;
    q.data_write<float>()[12]=limit;q.grad_ptr()[12]=limit;
    rejects([&]{run(2);});
    sgdStep(ps,2,{SgdArithmetic::Fused,true},stats);
    REQUIRE(q.data_read<float>()[12]==-limit && std::isfinite(stats[1].abs_change));
}
void sharing() {
    sgdStep({},1);
    Tensor p=unit(9),q=unit(9);
    auto g=std::make_shared<Tensor>(ShapeTag{},std::vector<size_t>{9});
    std::fill_n(g->data_write<float>(),9,.5f);
    p.setGrad(g);q.setGrad(g);
    Tensor* ps[]={&p,&q};SgdStats stats[2];
    sgdStep(ps,1,{SgdArithmetic::Separate,true},stats);
    REQUIRE(stats[0].grad_squared==2.25 && stats[1].abs_change==4.5);
    for(size_t i=0;i<9;++i)
        REQUIRE(p.data_read<float>()[i]==.5f && q.data_read<float>()[i]==.5f && p.grad_ptr()[i]==0);
    Tensor owner=unit(20);
    Tensor a=owner.slice(0,1,9),b=owner.slice(0,10,9),c=owner.slice(0,9,9);
    for(auto t:{&a,&b,&c}){attach(*t);std::fill_n(t->grad_ptr(),9,.5f);}
    Tensor* ranges[]={&a,&c};
    rejects([&]{sgdStep(ranges,.5f);});
    ranges[1]=&b;sgdStep(ranges,.5f);
    for(size_t i=0;i<20;++i)REQUIRE(owner.data_read<float>()[i]==(i==0||i==19?1.f:.75f));
    std::vector<Tensor> large;std::vector<Tensor*> ptrs;
    for(size_t i=0;i<73;++i)large.emplace_back(unit(i+1));
    for(auto& item:large)ptrs.push_back(&item);
    sgdStep(ptrs,.5f);
    for(auto item:ptrs)REQUIRE(item->data_read<float>()[0]==.75f);
}
void train() {
    Tensor p(ShapeTag{},{5});std::fill_n(p.data_write<float>(),5,1.f);p.requires_grad(true);
    Tensor* ps[]={&p};
    for(int step=0;step<12;++step){
        auto loss=(p*p).sum();
        AutoGrad::backward(loss.getRelatedNode(),false);
        REQUIRE(p.grad_ptr()!=nullptr && p.grad_ptr()[0]==std::ldexp(2.f,-step));
        sgdStep(ps,.25f,{SgdArithmetic::Separate,true});
        REQUIRE(p.grad_ptr()[4]==0 && p.data_read<float>()[4]==std::ldexp(.5f,-step));
    }
}
}
int main(){
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession guard;
#endif
    AutoGrad::EnableGrad=true;
    for(auto mode:{SgdArithmetic::Separate,SgdArithmetic::Fused})for(bool clear:{false,true})
        for(bool audit:{false,true})for(size_t n:{1,3,4,7,8,9,15,16,17,31,784,1025,200704})
            compare(n,mode,clear,audit,937);
    badInputs();sharing();train();
    std::array<std::thread,4> pool;
    for(unsigned j=0;j<pool.size();++j)pool[j]=std::thread([j]{
        for(size_t n=9;n<99;++n)compare(n,SgdArithmetic::Separate,true,true,j);
    });
    for(auto& t:pool)t.join();
    std::puts("PASS SGD arithmetic, audit, tails, alias, failure atomicity, training, concurrent models");
}
