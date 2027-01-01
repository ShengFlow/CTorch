#include "Tensor.h"
#include "AutoGrad.h"
#include "C3/C3Cleanup.h"
#include "C3/C3RuntimeStats.h"
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <chrono>
#include <thread>
#include <string_view>
#include <vector>
using namespace ct;
static void require(bool ok){if(!ok)throw std::runtime_error("region parity");}
static Tensor make(std::vector<size_t> shape,float v) {
    Tensor t(ShapeTag{},shape,DType::kFloat,DeviceType::kCPU);
    for(size_t i=0;i<t.numel();++i)t.data_write<float>()[i]=v;
    return t;
}
static void verify(const Tensor& t,float v){
    auto dense=t.contiguous();
    for(size_t i=0;i<t.numel();++i) {
        auto actual=dense.data_read<float>()[i];
        if(!(std::abs(actual-v)<1e-5f*(1+std::abs(v)))) {
            fprintf(stderr,"index=%zu actual=%g expected=%g\n",i,actual,v);require(false);
        }
    }
}
template<class F> static void hot(const char* name,F fn){
    auto start=std::chrono::steady_clock::now();
    auto before=c3::runtime::snapshot();
    int i=0;
    do {
        fn(); ++i;
        if(i%32==0)std::this_thread::yield();
        if(std::chrono::steady_clock::now()-start>std::chrono::seconds(20))break;
    } while(c3::runtime::snapshot().region_dispatches<before.region_dispatches+10);
    auto after=c3::runtime::snapshot();
    printf("%s iterations=%d compiled=%" PRIu64 " epilogue=%" PRIu64 " ew=%" PRIu64 "\n",name,i,
      after.region_dispatches-before.region_dispatches,after.epilogues-before.epilogues,
      after.ew_chains-before.ew_chains);fflush(stdout);
    require(after.region_dispatches>=before.region_dispatches+10);
    const std::string_view kind(name);
    if(kind=="ew")require(after.ew_chains>before.ew_chains);
    else if(kind!="reduce")require(after.epilogues>before.epilogues);
}
int main(){
    c3::ProcessSession session;
    AutoGrad::EnableGrad=false;
    auto x=make({8,16},.25f), w=make({16,32},.125f), b=make({32},.25f);
    hot("bias",[&]{verify(x.matmul(w)+b,.75f);});
    hot("relu",[&]{verify((x.matmul(w)+b).relu(),.75f);});
    hot("tanh",[&]{verify((x.matmul(w)+b.broadcast_to({8,32})).tanh(),std::tanh(.75f));});
    hot("ew",[&]{verify((x*2.f+.25f).tanh(),std::tanh(.75f));});
    hot("reduce",[&]{verify((x*2.f+.25f).sum(1,true),12.f);});
    // A dense reduction must never be sliced at flat input offsets.
    // Exercise the exact threshold, sub-vector widths, odd tails and alias reads.
    for (const auto cols : {3u, 7u, 129u, 512u}) {
        const size_t rows = cols == 512 ? 512 : 31;
        auto left = make({rows,cols},0), add = make({rows,cols},0);
        std::vector<double> expected(rows);
        for (size_t i=0;i<rows*cols;++i) {
            float a = float(int(i%31)-15)/32, c = float(int(i%11)-5)/16;
            left.data_write<float>()[i] = a;
            add.data_write<float>()[i] = c;
            expected[i/cols] += double(a)*a+c;
        }
        hot("reduce",[&]{
            auto y = (left*left+add).sum(1,true);
            require(y.shape()==std::vector<size_t>{rows,1});
            auto* result = y.data_read<float>();
            for (size_t j=0;j<rows;++j) require(result[j]==expected[j]);
        });
    }
    auto a=x.matmul(w);
    auto alias=a.shallow();
    auto z=a+b;
    x.data_write<float>()[0]=8; w.zero(); b.zero();
    require(alias.data_read<float>()[0]==.5f);
    alias.data_write<float>()[0]=4;
    require(a.data_read<float>()[0]==4);
    verify(z,.75f);
    auto zz=z.transpose(0,1);
    verify(zz,.75f);
    auto q=make({4,16},.5f);
    auto r=q*2.f;
    auto slice=r.slice(1,1,2);
    verify(slice,1.f);
    r.relu_();verify(r,1.f);
    auto y=(q*2.f)+q;
    std::thread reader([&]{verify(y,1.5f);}); verify(y,1.5f); reader.join();
    for(int i=0;i<24;++i) {
        auto t=make({size_t(4+i%3),16},.25f);
        verify((t*2.f+.25f).relu(),.75f);
    }
    AutoGrad::EnableGrad=true;
    q.requires_grad(true);
    auto loss=(q*q).sum();
    AutoGrad::backward(loss.getRelatedNode(),false);verify(q.grad(),1.f);
    puts("PASS alias/view/update/dynamic/read/grad");
}
