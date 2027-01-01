#include "AutoGrad.h"
#include "Tensor.h"
#include "C3/C3Cleanup.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace ct;
using Shape=std::vector<size_t>;
static void require(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
static void equal(float a,float b,const char* why) {
    require((std::isnan(a)&&std::isnan(b))||std::bit_cast<unsigned>(a)==std::bit_cast<unsigned>(b),why);
}
static Tensor filled(Shape dims,float c) {
    Tensor t(ShapeTag{},dims);
    std::fill_n(t.data_write<float>(),t.numel(),c);
    return t;
}
static void check(const Tensor& t,float c,const char* why) {
    for(size_t i=0;i<t.numel();++i) equal(t.data_read<float>()[i],c,why);
}
static void independent(size_t m,size_t n) {
    auto b=filled({n},2),x=filled({m,n},5);
    x.requires_grad(true);
    auto block=b.broadcast_to({m,n});
    require(bool(block.storage().pendingValue()),"expected compact row");
    b.data_write<float>()[0]=123;
    auto before=x+block;
    auto other=block.shallow();
    auto view=other.reshape({n,m});
    view.data_write<float>()[0]=7;
    check(before,7,"branch overwritten");
    auto after=x+block;
    equal(after.data_read<float>()[0],12,"write through alias lost");
    equal(after.data_read<float>()[n],7,"rows shared after mutation");
    equal(b.data_read<float>()[0],123,"source storage alias");
    for(size_t i=1;i<block.numel();++i) equal(block.data_read<float>()[i],2,"dense copy");
    auto t=filled({m,n},4)*.25f;
    auto y=x+t;
    auto z=x+t;
    t.data_write<float>()[2]=17;
    check(y,6,"first branch");check(z,6,"second branch");
    equal((x+t).data_read<float>()[2],22,"materialized input overwritten");
}
static void grad() {
    auto b=filled({1,17},.5f),x=filled({9,17},2),u=filled({9,17},.25f);
    b.requires_grad(true);x.requires_grad(true);
    auto bias=b.broadcast_to({9,17});
    auto sx=u*3.f;
    u.data_write<float>()[0]=1;
    auto d=(x+bias)+sx;
    auto loss=(d*d).sum();
    AutoGrad::backward(loss.getRelatedNode(),false);
    check(x.grad(),6.5f,"lhs grad");check(b.grad(),58.5f,"row grad");
    // A grad-enabled RHS must retain both derivative paths.
    auto a=filled({5,11},1),v=filled({5,11},3);
    a.requires_grad(true);v.requires_grad(true);
    auto q=(a+v*.125f).sum();AutoGrad::backward(q.getRelatedNode(),false);
    check(a.grad(),1,"two branches lhs");check(v.grad(),.125f,"two branches rhs");
}
static void rounding() {
    const float h=std::numeric_limits<float>::max(),inf=std::numeric_limits<float>::infinity();
    const float e=std::ldexp(1.f,-23);
    std::array<float,11> xs={-1,-h,h,-0.f,0.f,1,-inf,inf,.5f,.125f,-.125f};
    std::array<float,11> ys={1-e,h,-h,-0.f,-0.f,inf,inf,-inf,.1f,.125f,-.125f};
    for(float k : {1+e,2.f,.75f,-1.f,0.f}) {
        auto x=filled({5,11},0),y=filled({5,11},0);
        x.requires_grad(true);
        for(size_t i=0;i<55;++i){x.data_write<float>()[i]=xs[i%11];y.data_write<float>()[i]=ys[i%11];}
        auto v=y*k;
        require(bool(v.storage().pendingValue()),"expected captured multiply");
        auto d=x+v;
        for(size_t i=0;i<55;++i) {
            volatile float p=ys[i%11]*k;
            equal(d.data_read<float>()[i],xs[i%11]+p,"multiply and add contracted");
        }
    }
}
static void shared() {
    auto t=filled({31},3).broadcast_to({23,31});
    std::array<std::thread,6> threads;
    std::array<const float*,6> addresses{};
    for(size_t i=0;i<threads.size();++i) threads[i]=std::thread([&,i]{
        addresses[i]=t.data_read<float>();
        for(int rep=0;rep<100;++rep) check(t,3,"concurrent readers");
    });
    for(auto& th:threads) th.join();
    for(auto p:addresses)require(p==addresses[0],"multiple publications");
}
// Both lock orders, same-storage use and concurrent materialization.
static void concurrentPrefix() {
    auto x=filled({7,11},2);
    for(int r=0;r<90;++r) {
        auto a=x*2.f,b=x*3.f;
        std::thread ab([&]{check(a+b,10,"a+b");});
        std::thread ba([&]{check(b+a,10,"b+a");});
        std::thread aa([&]{check(a+a,8,"self prefix");});
        std::thread read([&]{check(a.relu(),4,"unary prefix");check(b,6,"concurrent value");});
        ab.join();ba.join();aa.join();read.join();
    }
}
// A private RHS can be shared until any external pointer is handed out.
// Copies and reshape views must continue to see one stable public address.
static void forkedPending() {
    for(int rep=0;rep<85;++rep) {
        auto x=filled({8,13},2.f);
        auto b=x*3.f;
        auto alias=b.shallow();
        auto other=alias.reshape({13,8});
        auto first=x+b;
        auto second=x*b;
        auto* pub=alias.data_write<float>();
        require(b.data_read<float>()==pub && other.data_read<float>()==pub,"alias identity");
        std::fill_n(pub,104,9.f);
        auto third=x+b;
        std::fill_n(pub,104,12.f);
        check(first,8.f,"saved before publication");
        check(second,12.f,"shared old version");
        check(third,11.f,"new snapshot after escape");
        check(other,12.f,"written alias");
        require(b.data_read<float>()==pub,"raw address moved");
        auto a=x*4.f;
        auto c=a+a;
        std::fill_n(a.data_write<float>(),104,1.f);
        check(c,16.f,"aliased prefix extension");
        auto t=x*2.f;
        auto y=x+t;
        auto z=x*t;
        const float* exposed=t.data_read<float>();
        std::thread u([&]{check(y,6.f,"reader one");});
        std::thread v([&]{check(z,8.f,"reader two");});
        // Writes to the public storage must not race with private readers.
        std::fill_n(t.data_write<float>(),104,3.f);
        u.join();v.join();
        require(t.data_read<float>()==exposed,"read pointer moved");
        check(t,3.f,"visible changes");
    }
}
int main(){
    c3::ProcessSession session;
    AutoGrad::EnableGrad=true;
    independent(9,17);independent(5,1);independent(33,128);
    grad();rounding();shared();concurrentPrefix();forkedPending();
    std::puts("PASS delayed Add, escaped aliases, snapshots, branches, gradients, rounding, readers");
}
