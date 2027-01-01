#include "AutoGrad.h"
#include "CtorchScheduler.h"
#include "Tensor.h"
#include "C3/C3Cleanup.h"
#include "C3/C3Engine.h"
#include "C3/C3RuntimeStats.h"
#include <algorithm>
#include <atomic>
#include <barrier>
#include <thread>
#include <array>
#include <cstdio>
#include <memory>
#include <vector>
using namespace ct;
using namespace ct::c3;
constexpr size_t N=32;
static size_t bad(const Tensor& out,bool transpose) {
    auto t=out.contiguous();
    auto* data=t.data_read<float>();
    size_t errors=0;
    for(size_t i=0;i<N;++i)for(size_t j=0;j<N;++j)
        errors+=data[i*N+j]!=float((transpose?j*N+i:i*N+j)+1);
    return errors;
}
static auto count(){return runtime::snapshot().compiled_dispatches;}
static int concurrent(const Tensor& x) {
    Graph g;
    auto d=TensorDesc::fromShape({N,N});
    auto a=g.addInput(d),b=g.addInput(d);
    auto q=g.addNode(ct::c3::AddNode{d,d},{a,b},d);
    g.markOutput(g.addNode(ct::c3::ReLUNode{d},{q},d));
    CompileOptions opts;opts.enable_fusion=false;
    auto kernel=C3Engine::getInstance().compile(g,opts);
    if(!kernel)return 103;
    Tensor zeros(ShapeTag{},{N,N});zeros.zero();
    bool rejected=false;
    try {(void)kernel->execute({x.transpose(0,1),zeros});}
    catch(const std::exception&){rejected=true;}
    if(!rejected)return 104;
    constexpr unsigned workers=4,reps=192;
    std::array<std::thread,workers> pool;
    std::atomic<int> wrong=0;
    std::barrier line(workers);
    const auto before=getMultiNodeExecTiming().calls;
    for(auto& th:pool)th=std::thread([&]{
        const std::vector<Tensor> args{x,zeros};
        line.arrive_and_wait();
        for(unsigned j=0;j<reps;++j) {
            auto out=kernel->execute(args);
            if(out.size()!=1 || bad(out.front(),false))++wrong;
        }
    });
    for(auto& th:pool)th.join();
    auto delta=getMultiNodeExecTiming().calls-before;
    std::printf("SHARED MULTI calls=%llu failures=%d\n",(unsigned long long)delta,wrong.load());
    return wrong.load() || delta!=workers*reps?105:0;
}
int main(){
    ProcessSession session;
    AutoGrad::EnableGrad=false;
    auto& reg=C3KernelRegistry::getInstance();
    auto x=Tensor(ShapeTag{},{N,N}),id=Tensor(ShapeTag{},{N,N});
    for(size_t i=0;i<N*N;++i){
        id.data_write<float>()[i]=i/N==i%N?1.f:0.f;
        x.data_write<float>()[i]=float(i+1);
    }
    auto t=x.transpose(0,1);
    int failures=0;
    for(op tag:{op::MatMul,op::ReLU,op::Add}){
        reg.uninstallAll();
        const bool unary=tag==op::ReLU,mm=tag==op::MatMul;
        Tensor zeros(ShapeTag{},{N,N});zeros.zero();
        auto& b=mm?id:zeros;
        auto call=[&](Tensor& a){return unary?a.relu():mm?a.matmul(b):a+b;};
        auto ref=call(t);
        auto base=bad(ref,true);
        Graph g;
        auto d=TensorDesc::fromShape({N,N});
        auto ai=g.addInput(d);
        if(unary)g.markOutput(g.addNode(ct::c3::ReLUNode{d},{ai},d));
        else {
            auto bi=g.addInput(d);
            g.markOutput(mm?g.addNode(ct::c3::MatMulNode{d,d},{ai,bi},d):
                            g.addNode(ct::c3::AddNode{d,d},{ai,bi},d));
        }
        CompileOptions opts;opts.enable_fusion=false;
        auto kernel=C3Engine::getInstance().compile(g,opts);
        if(!kernel)return 80;
        KernelShapeInfo info;info.lhs_shape=info.out_shape={N,N};
        if(!unary)info.rhs_shape={N,N};
        if(mm){info.is_matmul=true;info.M=info.N=info.K=N;}
        reg.install(tag,DeviceType::kCPU,kernel,info);
        auto dense=unary?reg.tryExecuteUnary(tag,x):reg.tryExecute(tag,x,b);
        if(!dense||bad(*dense,false))return 90;
        auto view=unary?reg.tryExecuteUnary(tag,t):reg.tryExecute(tag,t,b);
        auto vb=view?bad(*view,true):0;
        auto initial=count();
        auto cold=bad(call(t),true);auto hits=count()-initial;
        auto params=x.shallow();params.requires_grad(true);
        AutoGrad::EnableGrad=true;
        auto before=count();auto ag=call(params);auto tracked=count()-before;
        auto badag=bad(ag,false);
        AutoGrad::EnableGrad=false;
        size_t directBad=0;
        bool trapped=false;
        try {
            std::vector<Tensor> args{t};if(!unary)args.push_back(b);
            directBad=bad(kernel->execute(args).at(0),true);
        } catch(const std::exception&){trapped=true;}
        std::printf("GUARD op=%d base_bad=%zu registry_hit=%d view_bad=%zu public_hits=%zu public_bad=%zu tracked_hits=%zu tracked_bad=%zu direct_bad=%zu rejected=%d\n",
            int(tag),base,int(view.has_value()),vb,size_t(hits),cold,size_t(tracked),badag,directBad,int(trapped));
        failures+=bool(base||vb||view||hits||cold||tracked||badag||directBad||!trapped);
        // Explicit noncontiguous RHS and shape alias, cached dense inputs
        // after rejection, and a same-shape change of precision.
        if(!unary)failures+=bool(reg.tryExecute(tag,x,t));
        Tensor d64(ShapeTag{},{N,N},DType::kDouble);
        failures+=bool(unary?reg.tryExecuteUnary(tag,d64):reg.tryExecute(tag,d64,d64));
        auto again=unary?reg.tryExecuteUnary(tag,x):reg.tryExecute(tag,x,b);
        if(!again||bad(*again,false))++failures;
        auto moved=x.reshape({N*N});
        try {
            std::vector<Tensor> args{moved};if(!unary)args.push_back(b);
            (void)kernel->execute(args);++failures;
        }catch(const std::exception&){}
        // Verify the actual training graph after priming an inference kernel.
        AutoGrad::EnableGrad=true;
        auto score=ag.sum();
        AutoGrad::backward(score.getRelatedNode(),false);
        auto grad=params.grad().contiguous();
        if (grad.sizes()!=params.sizes())return 101;
        for(size_t i=0;i<N*N;++i)if(grad.data_read<float>()[i]!=1.f)return 102;
        AutoGrad::EnableGrad=false;
    }
    reg.uninstallAll();
    if (failures)return failures;
    return concurrent(x);
}
