#include <thread>
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
#include "AutoGrad.h"
#include "Tensor.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
using namespace ct;
using Shape = std::vector<size_t>;
static int failures;
static void check(bool ok) { if (!ok) throw std::runtime_error("mismatch"); }

template<class F>
void probe(const char* name, Shape input, F forward, int rounds=1) {
    try {
        Tensor x(ShapeTag{}, input, DType::kFloat, DeviceType::kCPU);
        for (size_t i=0;i<x.numel();++i) x.data_write<float>()[i]=0.125f*(i+1);
        x.requires_grad(true);
        double worst=0;
        for(int k=0;k<rounds;++k) {
            x.zero_grad();
            auto y=forward(x);
            if(!y.requires_grad()) throw std::runtime_error("detached");
            Tensor w(ShapeTag{},y.shape(),DType::kFloat,DeviceType::kCPU);
            for(size_t i=0;i<w.numel();++i) w.data_write<float>()[i]=(int(i%13)-4)*0.125f;
            auto loss=(y*w).sum();
            AutoGrad::backward(loss.getRelatedNode(),false);
            auto g=x.grad().contiguous();
            check(g.shape()==input && g.data_read<float>());
            // Central differences use logical forward values and a double dot product.
            auto score=[&] {
                auto z=forward(x).contiguous();
                double s=0;
                for(size_t i=0;i<z.numel();++i) s+=double(z.template data_read<float>()[i])*w.data_read<float>()[i];
                return s;
            };
            AutoGrad::EnableGrad=false;
            for(size_t i=0;i<x.numel();++i) {
                auto& a=x.data_write<float>()[i]; float v=a;
                a=v+0.015625f; double hi=score();
                a=v-0.015625f; double lo=score(); a=v;
                double fd=(hi-lo)*32, grad=g.data_read<float>()[i];
                worst=std::max(worst,std::abs(fd-grad));
                if(!(std::abs(fd-grad)<0.0001)) {
                    printf("%s index=%zu grad=%g fd=%g\n",name,i,grad,fd);
                    check(false);
                }
            }
            AutoGrad::EnableGrad=true;
            for(size_t i=0;i<x.numel();++i) x.data_write<float>()[i]-=g.data_read<float>()[i]/128;
        }
        printf("PASS %s rounds=%d max_abs=%g\n",name,rounds,worst);
    } catch(const std::exception& e) {
        AutoGrad::EnableGrad=true; ++failures; printf("FAIL %s %s\n",name,e.what());
    }
    fflush(stdout);
}
int main() {
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession session;
#endif
    AutoGrad::EnableGrad=true;
    probe("control",{2,3},[](auto& x){return x*2.f;});
    probe("reshape_control",{2,3},[](auto& x){return (x*2.f).reshape({3,2});});
    probe("dense_contiguous",{2,3},[](auto& x){return (x*2.f).contiguous();});
    probe("transpose_contiguous",{2,3},[](auto& x){return (x*2.f).transpose(0,1).contiguous();});
    probe("offset_contiguous",{2,3},[](auto& x){return (x*2.f).slice(0,1,1).contiguous();});
    probe("clone",{2,3},[](auto& x){return (x*2.f).clone();});
    probe("to_same",{2,3},[](auto& x){return (x*2.f).to(DType::kFloat);});
    probe("to_roundtrip",{2,3},[](auto& x){return (x*2.f).to(DType::kDouble).to(DType::kFloat);});
    probe("branch",{2,3},[](auto& x){
        auto y=x*2.f;
        return y.clone()+y.contiguous()+y.to(DType::kFloat);
    },8);
    probe("transpose_cast",{2,3},[](auto& x){
        return (x*2.f).transpose(0,1).to(DType::kDouble).to(DType::kFloat);
    });
    probe("transpose_clone",{2,3},[](auto& x){
        return (x*2.f).transpose(0,1).clone().contiguous();
    });
    probe("same_device",{2,3},[](auto& x){return (x*2.f).to(DeviceType::kCPU);});
    probe("strided_reduction",{2,3},[](auto& x){
        return x.transpose(0,1).mean(1,true)+x.transpose(0,1).sum(1,true);
    });
    probe("moved",{2,3},[](auto& x){
        Tensor a=x.clone(), b(std::move(a)), c;
        c=std::move(b);
        return c*2.f;
    });
    try {
        Tensor original(ShapeTag{},{2,3},DType::kFloat,DeviceType::kCPU);
        original.ones();
        std::weak_ptr<Tensor> observers[8];
        std::vector<std::thread> workers;
        for (int i=0;i<8;++i) workers.emplace_back([&,i]{observers[i]=original.getWeakPtr();});
        for (auto& t:workers) t.join();
        for (auto& w:observers) {
            check(w.lock().get()==&original);
            check(!w.owner_before(observers[0])&&!observers[0].owner_before(w));
        }
        original.requires_grad(true);
        Tensor x(std::move(original));
        check(observers[0].expired() && x.getWeakPtr().lock().get()==&x);
        auto c=x.clone();
        c.data_write<float>()[0]=3;
        check(x.data_read<float>()[0]==1);
        check(!x.detach().requires_grad()&&!x.to(DType::kInt).requires_grad());
        AutoGrad::EnableGrad=false;
        check(!x.contiguous().requires_grad()&&!x.clone().requires_grad()&&!x.to(DType::kFloat).requires_grad());
        AutoGrad::EnableGrad=true;
        auto loss=(x.clone()*2.f).sum();
        AutoGrad::backward(loss.getRelatedNode(),true);
        AutoGrad::backward(loss.getRelatedNode(),false);
        auto g=x.grad();
        for(size_t i=0;i<6;i++)check(g.data_read<float>()[i]==4);
        puts("PASS observer lifetime, no-grad, storage and repeated backward");
    } catch(const std::exception& e) {
        AutoGrad::EnableGrad=true; ++failures; printf("FAIL lifecycle %s\n",e.what());
    }
    try {
        Tensor x(ShapeTag{},{2,3},DType::kDouble,DeviceType::kCPU);
        x.ones(); x.requires_grad(true);
        for(int step=0;step<2;++step) {
            auto loss=(x.to(DType::kFloat)*2.f).sum();
            AutoGrad::backward(loss.getRelatedNode(),false);
            auto g=x.grad();
            check(g.dtype()==DType::kDouble);
            for(size_t i=0;i<6;i++) check(g.data_read<double>()[i]==2*(step+1));
        }
        puts("PASS float64 leaf accumulation");
    } catch(const std::exception& e) {
        ++failures;printf("FAIL double leaf %s\n",e.what());
    }
    return failures!=0;
}
