// Direct CtorchScheduler API used by the original region tests.
#include "Tensor.h"
#include "CtorchScheduler.h"
#include "AutoGrad.h"
#include "C3/C3Cleanup.h"
#include "C3/C3RuntimeStats.h"
#include <barrier>
#include <thread>
#include <atomic>
#include <cstdio>
#include <cmath>
#include <cstdlib>
using namespace ct;
using namespace ct::c3;
static Tensor make(float v){
    Tensor t(ShapeTag{},{32,32});
    std::fill_n(t.data_write<float>(),1024,v);
    return t;
}
static bool delayed(const Tensor& t) {return t.isLazyBox() || bool(t.storage().pendingValue());}
static auto calls() {return ct::c3::runtime::snapshot().region_dispatches;}
static bool all(const Tensor& t,float expected){
    if(t.numel()!=1024)return false;
    auto* data=t.data_read<float>();
    for(size_t i=0;i<1024;++i)if(data[i]!=expected)return false;
    return true;
}
int main(){
    ProcessSession session;
    AutoGrad::EnableGrad=false;
    auto& s=CtorchScheduler::getInstance();auto& mgr=C3HotPathManager::instance();
    auto& registry=RegionFusionRegistry::getInstance();
    auto left=make(.5f),right=make(.25f),bias=make(1.f);
    for(int i=0;i<5;++i){
        auto first=s.dispatch<op::MatMul>(left,right);
        auto second=s.dispatch<op::Add>(first,bias);
        auto result=s.dispatch<op::ReLU>(second);
        (void)result.data_read<float>();
    }
    mgr.waitForPendingCompiles();
    if(!registry.entryCount())return 2;
    const bool enabled=!(std::getenv("C3_PREWALK") && std::string_view(std::getenv("C3_PREWALK"))=="0");
    int bad=0;
    auto check=[&](bool ok,const char* message) {
        if(!ok){++bad;std::fprintf(stderr,"FAIL %s\n",message);}
    };
    for(int k=0;k<7;++k) {
        s.resetRegionFusion();
        auto x=make(.5f),w=make(.25f),b=make(1.f),other=make(7.f);
        auto* old=x.data_write<float>();
        auto mm=s.dispatch<op::MatMul>(x,w);
        const bool deferred=delayed(mm);
        auto before=calls();
        if(k==1) std::fill_n(old,1024,2.f);
        if(k==2)std::fill_n(mm.data_write<float>(),1024,9.f);
        auto added=s.dispatch<op::Add>(k==3?other:mm,b);
        if(k==4)std::fill_n(added.data_write<float>(),1024,11.f);
        if(k==5)std::fill_n(b.data_write<float>(),1024,3.f);
        auto out=s.dispatch<op::ReLU>(k==6?other:added);
        float ref=k==2?10:k==3?8:k==4?11:k==6?7:5;
        size_t errors=0;
        for(int i=0;i<1024;++i)errors+=out.data_read<float>()[i]!=ref;
        float v=added.data_read<float>()[0],u=mm.data_read<float>()[0];
        if(v!=(k==6?5:ref) || u!=(k==2?9:4))++errors;
        printf("CASE %d deferred=%d/%d mm=%g add=%g expected=%g actual=%g bad=%zu\n",k,int(deferred),int(delayed(added)),u,v,ref,out.data_read<float>()[0],errors);
        bad+=errors!=0;
        const bool safe=k==0 || k==1 || k==5;
        check(calls()==before+(enabled && safe),"unexpected region/fallback");
        check(deferred==enabled,"missing prewalk");

    }
    // Crossed chains and forks must not depend on scheduler order.
    s.resetRegionFusion();
    auto mm=[&](const Tensor& q){return s.dispatch<op::MatMul>(q,right);};
    auto add=[&](const Tensor& q,const Tensor& v){return s.dispatch<op::Add>(q,v);};
    auto act=[&](const Tensor& q){return s.dispatch<op::ReLU>(q);};
    auto first=mm(left),second=mm(make(.75f));
    auto q1=add(first,bias),q2=add(second,bias),q3=add(first,make(4.f));
    first.data_write<float>()[0]=99;
    check(all(act(q2),7) && all(act(q1),5) && all(act(q3),8),"interleaved forks");
    check(all(act(q1),5),"repeated consumer");
    // A new bias geometry must not be executed by the old registration.
    auto row=Tensor(ShapeTag{},{32});
    std::fill_n(row.data_write<float>(),32,2.f);
    auto old=mm(left);
    auto base=calls();
    check(all(act(add(old,row)),6) && calls()==base,"bias guard");
    // An observed intermediate may subsequently be overwritten through any alias.
    auto observed=add(mm(left),bias);
    auto alias=observed.reshape({16,64});
    auto* ptr=alias.data_write<float>();std::fill_n(ptr,1024,12.f);
    base=calls();
    check(all(act(observed),12) && calls()==base,"view invalidation");
    // Independent threads consume the same immutable root and their own roots.
    if(enabled) {
        auto root=mm(left);
        std::barrier gate(4);
        std::atomic<bool> good{true};
        std::vector<std::thread> pool;
        for(int t=0;t<4;++t)pool.emplace_back([&,t]{
            for(int step=0;step<48;++step){
                auto own=mm(make(float(1+t)));
                gate.arrive_and_wait();
                auto a=add(own,bias),b=add(root,make(float(t)));
                if(!all(act(a),8.f*(t+1)+1) || !all(act(b),4.f+t))good=false;
            }
        });
        for(auto& thread:pool)thread.join();
        check(good.load(),"concurrent registered dispatch");
    }
    auto reset=add(mm(left),bias);
    s.resetRegionFusion();
    base=calls();
    check(all(act(reset),5) && calls()==base,"scheduler reset");
    auto stale=add(mm(left),bias);
    registry.clear();
    base=calls();
    check(all(act(stale),5) && calls()==base,"registry clear");
    printf("FAILURES %d\n",bad);
    return bad!=0;
}
