#include "AutoGrad.h"
#include "Tensor.h"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <limits>
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
int main(){
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession session;
#endif
    AutoGrad::EnableGrad=true;
    const size_t n=(size_t(1)<<24)+1;
    int failures=0;
    for(int mode=0;mode<2;++mode){
        Tensor x(ShapeTag{},{n},DType::kFloat,DeviceType::kCPU,false);
        std::fill_n(x.data_write<float>(),n,.1f);x.requires_grad(true);
        auto loss=mode?x.mean(0):x.mean();
        AutoGrad::backward(loss.getRelatedNode(),false);
        auto g=x.grad();
        constexpr float expected=std::bit_cast<float>(0x337fffffu);
        const auto* grad=g.data_read<float>();
        size_t bad=0;
        for(size_t i=0;i<n;++i)bad+=grad[i]!=expected;
        printf("HUGE mode=%d n=%zu loss=%.12g actual=%.15g expected=%.15g bad=%zu\n",
              mode,n,loss.data_read<float>()[0],g.data_read<float>()[0],expected,bad);
        if(bad||loss.data_read<float>()[0]!=.1f)++failures;
    }
    return failures;
}
