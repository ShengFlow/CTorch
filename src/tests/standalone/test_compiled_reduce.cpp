#include "Tensor.h"
#include "AutoGrad.h"
#include "C3/C3Cleanup.h"
#include "C3/C3Engine.h"
#include "C3/C3RuntimeStats.h"
#include <algorithm>
#include <thread>
#include <cstdlib>
#include <chrono>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>
namespace cj=ct::c3;
using Dims=std::vector<size_t>;
using Desc=cj::TensorDesc;
static int failures=0,runs=0;
static void fail(const char* why,int a,int b) {
    std::fprintf(stderr,"FAIL %s %d %d\n",why,a,b);++failures;
}
static void compare(const Tensor& actual,const Tensor& expected,int code,int kind) {
    ++runs;
    if(actual.sizes()!=expected.sizes())return fail("shape",code,kind);
    for(size_t i=0;i<actual.numel();++i) {
        const float a=actual.data_read<float>()[i],b=expected.data_read<float>()[i];
        if(std::bit_cast<unsigned>(a)!=std::bit_cast<unsigned>(b)&&!(std::isnan(a)&&std::isnan(b))) {
            std::fprintf(stderr,"element %zu: actual %.12g expected %.12g\n",i,a,b);
            return fail("value",code,kind);
        }
    }
}
static auto compile(const cj::Graph& g, int optLevel = 3) {
    cj::CompileOptions opts;
    opts.opt_level=optLevel;
    opts.enable_fusion=false;
    auto k=cj::C3Engine::getInstance().compile(g,opts);
    if(!k)throw std::runtime_error("no compiled reduction");
    return k;
}
static void reject(cj::CompiledKernel& kernel,const Tensor& wrong) {
    ++runs;
    try { (void)kernel.execute({wrong}); }
    catch(const std::exception&) { return; }
    fail("unsafe kernel input accepted",wrong.sizes().size(),wrong.numel());
}
static void plain(Dims dims,int axis,bool keep,int optLevel=3) {
    Tensor x(ShapeTag{},dims);
    for(size_t i=0;i<x.numel();++i)x.data_write<float>()[i]=float(int(i%51)-29)*.025f;
    x.data_write<float>()[0]=1e30f;
    x.data_write<float>()[x.numel()-1]=-1e30f;
    auto ref=axis<0?x.sum():x.sum(axis,keep);
    cj::Graph g;auto d=Desc::fromShape(dims);
    auto id=g.addInput(d);
    g.markOutput(g.addNode(cj::SumReduceNode{d,axis,keep},{id},Desc::fromShape(ref.sizes())));
    auto k=compile(g,optLevel);
    auto out=k->execute({x});
    compare(out.at(0),ref,axis,dims.size());
    if(axis<0) {
        if(!k->outShape() || *k->outShape()!=Dims{})fail("missing scalar output shape",axis,0);
        reject(*k,Tensor(ShapeTag{},{1,1}));
        reject(*k,Tensor(ShapeTag{},dims,DType::kDouble));
        reject(*k,Tensor(ShapeTag{},{dims[1],dims[0]}).transpose(0,1));
        reject(*k,Tensor(PlaceholderTag{},dims));
    }
}
static void expr(int code,int mode) {
    const size_t m=7,n=541;
    Dims full{m,n},byRow{n},scalar{1};
    auto rhs=[&](int mode){return mode==0?scalar:mode==1?byRow:full;};
    Tensor x(ShapeTag{},full),y(ShapeTag{},rhs(mode)),z(ShapeTag{},rhs((mode+1)%3));
    cj::Graph g;auto a=Desc::fromShape(full),b=Desc::fromShape(y.sizes()),c=Desc::fromShape(z.sizes());
    auto ix=g.addInput(a),iy=g.addInput(b);size_t iz=0;
    if(code>>2)iz=g.addInput(c);
    auto binary=[&](int op,size_t l,size_t r,const Desc& d){
        if(op==1)return g.addNode(cj::MulNode{a,d},{l,r},a);
        return g.addNode(cj::AddNode{a,d},{l,r},a);
    };
    auto h=binary(code&3,ix,iy,b);
    if(code>>2)h=binary(code>>2,h,iz,c);
    g.markOutput(g.addNode(cj::SumReduceNode{a,1,true},{h},Desc::fromShape({m,1})));
    auto k=compile(g);
    if(mode==0) {
        ++runs;
        auto shape=x.reshape({n,m});
        std::vector<Tensor> wrong{shape,y};
        if(code>>2)wrong.push_back(z);
        bool rejected=false;
        try{(void)k->execute(wrong);}catch(const std::exception&){rejected=true;}
        if(!rejected)fail("same numel, wrong rank-2 extents",code,mode);
    }
    Tensor flat(ShapeTag{},full);
    std::vector<Tensor> input{x,y};
    if(code>>2)input.push_back(z);
    for(int trial=0;trial<5;++trial){
        for(auto* v:{&x,&y,&z})for(size_t i=0;i<v->numel();++i)
            v->data_write<float>()[i]=trial%2?.1f:float(int((i+trial)%23)-11)*.015f;
        float* xp=x.data_write<float>();
        if(trial==2){xp[0]=3e38f;xp[n-1]=-3e38f;xp[n]=std::numeric_limits<float>::infinity();}
        if(trial==3){xp[0]=1e30f;xp[n-1]=-1e30f;xp[2*n]=std::numeric_limits<float>::quiet_NaN();}
        if(trial==4)std::fill_n(xp,x.numel(),std::numeric_limits<float>::denorm_min());
        for(size_t j=0;j<x.numel();++j) {
            float q=y.data_read<float>()[j%y.numel()],r=z.data_read<float>()[j%z.numel()];
            volatile float v=(code&3)==1?xp[j]*q:xp[j]+q;
            flat.data_write<float>()[j]=!(code>>2)?v:(code>>2)==1?v*r:v+r;
        }
        auto out=k->execute(input);
        compare(out.at(0),flat.sum(1,true),code,mode);
    }
}
// Check changing inputs after compilation, not merely the compilation sample.
// The nonconstant dense RHS keeps the same graph signature on every call.
static void warmed() {
    constexpr size_t m=7,n=1031;
    Tensor x(ShapeTag{},{m,n}),y(ShapeTag{},{m,n}),b(ShapeTag{},{m,n}),flat(ShapeTag{},{m,n});
    auto* a=x.data_write<float>();auto* w=y.data_write<float>();auto* add=b.data_write<float>();
    std::fill_n(a,m*n,.1f);std::fill_n(w,m*n,1.f);std::fill_n(add,m*n,0.f);
    add[4*n]=.5f;
    auto run=[&]{return (x*y+b).sum(1,true);};
    auto count=[] {return cj::runtime::snapshot().region_dispatches;};
    auto start=std::chrono::steady_clock::now();
    const auto initial=count();
    while(count()<initial+5) {
        auto out=run();(void)out.data_read<float>()[0];
        if(std::chrono::steady_clock::now()-start>std::chrono::seconds(20))
            return fail("no warm region dispatch",0,0);
        std::this_thread::yield();
    }
    auto before=count();
    for(unsigned trial=0;trial<16;++trial) {
        std::fill_n(a,m*n,1.f);std::fill_n(w,m*n,1.f);
        a[0]=1e30f;a[n-1]=-1e30f;
        a[n]=a[n+1]=3e38f;a[n+2]=a[n+3]=-3e38f;
        a[2*n]=std::numeric_limits<float>::quiet_NaN();
        a[3*n]=std::numeric_limits<float>::infinity();
        a[3*n+1]=-a[3*n];
        a[4*n]=float(trial)-.5f;
        float e=std::ldexp(1.f,-23);
        std::fill_n(a+5*n,n,0.f);
        a[5*n]=1-e;w[5*n]=1+e;add[5*n]=-1.f;
        std::fill_n(a+6*n,n,std::numeric_limits<float>::denorm_min());
        auto* target=flat.data_write<float>();
        for(size_t i=0;i<m*n;++i){volatile float product=a[i]*w[i];target[i]=product+add[i];}
        auto prefix=x*y+b;
        a[4*n]=w[4*n]=add[4*n]=10000.f;
        auto actual=prefix.sum(1,true);
        compare(actual,flat.sum(1,true),-4,trial);
        add[4*n]=.5f;
    }
    if(count()!=before+16)fail("replayed without compiled dispatch",0,0);
}
int main() {
#ifdef _WIN32
    _putenv_s("C3_AUTO_POLICY","force");
#else
    setenv("C3_AUTO_POLICY","force",1);
#endif
    cj::ProcessSession session;AutoGrad::EnableGrad=false;
    plain({31,517},0,false);plain({31,517},1,true);
    plain({5,13,17},1,false);plain({4,7,13},2,true);plain({31,517},-1,false);
    // O4 must preserve the external host reduction ABI as well.
    plain({11,523},1,true,4);
    for(int code:{1,2,5,6,9,10})for(int mode:{0,1,2})expr(code,mode);
    warmed();
    std::printf("compiled reductions: %d checks, %d failures\n",runs,failures);
    return failures?1:0;
}
