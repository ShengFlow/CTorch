#include "Tensor.h"
#include "AutoGrad.h"
#include "C3/C3Cleanup.h"
#include "C3/C3RuntimeStats.h"
#include <cmath>
#include <bit>
#include <cstdio>
#include <stdexcept>
#include <atomic>
#include <thread>
#include <chrono>
static void check(bool b){if(!b)throw std::runtime_error("private output isolation");}
static float from(float x){return std::tanh(x*1.125f+.25f);}
static void same(float a,float b){check(std::isfinite(a)&&std::abs(a-b)<2.e-6f);}
int main() {
    ct::c3::ProcessSession session;
    AutoGrad::EnableGrad=false;
    Tensor x(ShapeTag{},{32768});
    for(size_t i=0;i<x.numel();++i)x.data_write<float>()[i]=float(int(i%47)-23)*.03125f;
    auto warm=[&]{return (x*1.125f+.25f).tanh();};
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(25);
    unsigned examples=0;
    while(examples<6 && std::chrono::steady_clock::now()<deadline) {
        auto y=warm();
        if(!y.storage().pendingValue()) {std::this_thread::yield();continue;}
        ++examples;
        auto view=y.view({128,256});
        auto alias=y.shallow();
        auto one=y*2.f;
        auto two=y+1.f;
        auto* external=alias.data_write<float>();
        external[9]=-8.f;
        auto three=y*4.f;
        external[9]=-4.f;
        // A shared read-only snapshot must see the pre-write value, even
        // if a raw pointer is retained, the owner is rebound or the view writes.
        view.data_write<float>()[13]=13.f;
        check(view.data_read<float>()[9]==-4.f && y.data_read<float>()[13]==13.f);
        y=Tensor();
        const auto* q=one.data_read<float>();const auto* r=two.data_read<float>();const auto* s=three.data_read<float>();
        for(size_t j=0;j<x.numel();++j){
            float v=from(x.data_read<float>()[j]);
            same(q[j],2.f*v);same(r[j],v+1);same(s[j],j==9?-32.f:v*4);
        }
        auto z=warm();
        auto before=z*3.f;
        std::thread reader([&] {same(before.data_read<float>()[5],3.f*from(x.data_read<float>()[5]));});
        z.data_write<float>()[5]=99.f;
        reader.join();
        same(before.data_read<float>()[5],3.f*from(x.data_read<float>()[5]));
    }
    check(examples==6 && ct::c3::runtime::snapshot().region_dispatches>0);
    std::puts("PASS private output sharing, raw reuse, alias, view, destruction, concurrent snapshots");
}
