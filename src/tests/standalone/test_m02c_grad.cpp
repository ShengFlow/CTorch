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
    auto b=[](Shape s){return [s](const Tensor& x){return x.broadcast_to(s);};};
    probe("vector",{3},b({8,3}),8);
    probe("row",{1,3},b({8,3}));
    probe("middle",{2,1,4},b({2,8,4}));
    probe("ones",{1,1,1},b({4,8,16}));
    probe("scalar",{},b({8,16}));
    probe("branches",{3},[](auto& x){return x.broadcast_to({8,3})+x.broadcast_to({8,3});});
    probe("chain",{3},[](auto& x){return (x+x).broadcast_to({1,3}).broadcast_to({8,3});});
    probe("strided",{3,2},[](auto& x){return x.slice(1,1,1).broadcast_to({3,4});});
    probe("reshape",{2,3},[](auto& x){return x.reshape({3,2});});
    probe("scalar_reshape",{},[](auto& x){return x.reshape({1});});
    probe("transpose",{2,3},[](auto& x){return x.transpose(0,1);});
    probe("slice",{2,3},[](auto& x){return x.slice(1,1,2);});
    probe("concat",{2,3},[](auto& x){return x.concat(x,1);});
    probe("sum",{2,3},[](auto& x){return x.sum(0,false);});
    probe("mean",{2,4},[](auto& x){return x.mean(1,true);});
    return failures!=0;
}
