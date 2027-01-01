#include "Tensor.h"
#include "AutoGrad.h"
#include "DeviceAllocator.h"
#include "../../AutoGrad/GradientDemand.h"
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <thread>
#include <barrier>
#include <stdexcept>
using namespace ct;

namespace {
void check(bool ok,const char* msg) { if(!ok)throw std::runtime_error(msg); }
void same(float x,float y) {
    if ((std::bit_cast<unsigned>(x)&0x7f800000u)==0x7f800000u || std::abs(x-y)>2e-5f) {
        std::fprintf(stderr,"got %.9g expected %.9g\n",x,y);
        throw std::runtime_error("value or gradient mismatch");
    }
}
struct Dirty final: CPUAllocator {
    void* allocate(size_t bytes,DeviceType d) override {
        auto* p=CPUAllocator::allocate(bytes,d);
        if(p)std::memset(p,0xff,bytes);
        return p;
    }
};
enum Case { Add,Sub,Mul,Div,Dot,Max,Min,MSE,MAE,Concat,Matmul };
Tensor run(int op,const Tensor& a,const Tensor& b) {
    switch(op) {
        case Add:return a+b;
        case Sub:return a-b;
        case Mul:return a*b;
        case Div:return a/b;
        case Dot:return a.dot(b);
        case Max:return a.max(b);
        case Min:return a.min(b);
        case MSE:return a.mse_loss(b);
        case MAE:return a.mae_loss(b);
        case Concat:return a.concat(b,0);
        default:return a.matmul(b);
    }
}
void test(int op,int mask) {
    std::fprintf(stderr,"op=%d mask=%d\n",op,mask);
    std::vector<size_t> shape=op==Matmul?std::vector<size_t>{2,2}:std::vector<size_t>{4};
    Tensor a(ShapeTag{},shape),b(ShapeTag{},shape);
    float x[]={1,4,2,8},y[]={2,1,4,2};
    std::copy_n(x,4,a.data_write<float>()); std::copy_n(y,4,b.data_write<float>());
    a.requires_grad(mask&1);b.requires_grad(mask&2);
    auto out=run(op,a,b);
    auto node=out.getRelatedNode();
    check(node && node->getUpStreamNodes().size()==2,"missing binary node");
    Tensor u(ShapeTag{},out.shape());
    for(size_t k=0;k<u.numel();++k)u.data_write<float>()[k]=float(k+1);
    AutoGrad::EnableGrad=false;
    auto full=node->backward({u});
    auto active=ct::autograd::detail::engineBackward(*node,{u});
    AutoGrad::EnableGrad=true;
    check(!ct::autograd::detail::demandOwner,"engine demand leaked");
    check(full.size()==2 && full[0]._grad.size()==1 && full[1]._grad.size()==1,"public pack contract");
    check(active.size()==(mask==3?2:1),"inactive pack emitted");
    for(auto& pack:active)check(pack._targetNode && (mask&(1<<pack._idx)),"wrong gradient target");
    auto loss=(out*u).sum();
    for(int round=1;round<=2;++round){
        AutoGrad::backward(loss.getRelatedNode(),round==1);
        check(bool(a.grad_ptr())==bool(mask&1)&&bool(b.grad_ptr())==bool(mask&2),"inactive leaf allocated");
        for(int k=0;k<4;k++){
            float g=float(k+1),da=0,db=0;
            switch(op) {
            case Add:da=g;db=g;break;
            case Sub:da=g;db=-g;break;
            case Mul:da=g*y[k];db=g*x[k];break;
            case Div:da=g/y[k];db=-g*x[k]/(y[k]*y[k]);break;
            case Dot:da=y[k];db=x[k];break;
            case Max:da=x[k]>y[k]?g:0;db=g-da;break;
            case Min:da=x[k]<y[k]?g:0;db=g-da;break;
            case MSE:da=(x[k]-y[k])/2;db=-da;break;
            case MAE:da=x[k]>y[k]?0.25f:-0.25f;db=-da;break;
            case Concat:da=g;db=g+4;break;
            case Matmul:
                for(int j=0;j<2;j++) {
                    da+=float(2*(k/2)+j+1)*y[2*(k%2)+j];
                    db+=x[2*j+k/2]*float(2*j+k%2+1);
                }
                break;
            }
            same(full[0]._grad[0].data_read<float>()[k],da);
            same(full[1]._grad[0].data_read<float>()[k],db);
            if(mask&1)same(a.grad_ptr()[k],da*round);
            if(mask&2)same(b.grad_ptr()[k],db*round);
        }
    }
}
void saved() {
    Tensor x(ShapeTag{},{3,4}); x.ones();x.requires_grad(true);
    auto original=x.getRelatedNode();
    auto y=x*x;
    auto n=y.getRelatedNode();
    const auto& s=n->getInputs().at(0);
    check(s.requires_grad() && s.data_read<float>()==x.data_read<float>(),"storage or requires_grad");
    std::weak_ptr<Node> weak;
    {
        std::shared_ptr<Node> results[8];
        std::vector<std::thread> threads;
        std::barrier sync(8);
        for(int i=0;i<8;++i)threads.emplace_back([&,i]{sync.arrive_and_wait();results[i]=s.getRelatedNode();});
        for(auto& t:threads)t.join();
        for(auto& p:results)check(p && p==results[0] && p!=original,"saved leaf publication");
        weak=results[0];
    }
    Tensor copy=s;
    check(copy.getRelatedNode()!=original && copy.getRelatedNode()!=s.getRelatedNode(),"public copy aliases");
    auto l=y.mean();
    AutoGrad::backward(l.getRelatedNode(),false);
    check(weak.expired(),"saved node leaked");
    for(int i=0;i<12;i++)same(x.grad_ptr()[i],2.f/12);
    auto v=x.transposeNoGrad(0,1);
    auto moved=std::move(v);
    auto anchor=moved.getRelatedNode();
    Tensor assigned;
    assigned=std::move(moved);
    check(assigned.getRelatedNode()==anchor,"leaf rebind");
    auto z=assigned.sum();
    AutoGrad::backward(z.getRelatedNode(),false);
    for(int i=0;i<12;i++)same(assigned.grad_ptr()[i],1);
    auto detached=x.reshapeNoGrad({12});
    detached.detach_autograd();
    check(!detached.getRelatedNode(),"detached node resurrected");
}
void dirty() {
    Tensor a(ShapeTag{},{2,0}), b(ShapeTag{},{0,3});
    auto out=a.matmul(b);
    check(out.numel()==6,"K=0 output size");
    for(int i=0;i<6;++i)same(out.data_read<float>()[i],0);
    Tensor v(ShapeTag{},{1,3});
    for(int i=0;i<3;++i)v.data_write<float>()[i]=float(i+1);
    auto m=v.broadcast_to({5,3});
    for(int i=0;i<15;++i)same(m.data_read<float>()[i],float(1+i%3));
    auto avg=m.mean();
    same(avg.item<float>(),2);
    check(avg.dim()==0 && avg.dtype()==DType::kFloat,"mean scalar layout");
    // A column slice is neither contiguous nor a dense transpose. Its product
    // must initialize the dirty destination before the accumulating fallback.
    Tensor padded(ShapeTag{},{2,4});
    float a0[]={99,1,2,99,99,3,4,99};
    std::copy_n(a0,8,padded.data_write<float>());
    auto columns=padded.sliceNoGrad(1,1,2);
    auto square=columns.matmul(columns);
    float expected[]={7,10,15,22};
    for(int i=0;i<4;i++)same(square.data_read<float>()[i],expected[i]);
    same(columns.mean().item<float>(),2.5f);
    auto empty=Tensor(ShapeTag{},{0,2}).matmul(columns);
    check(empty.numel()==0,"empty product");
    same(m.sum().item<float>(),30);
    auto product=m.transpose(0,1).matmul(m);
    for(int i=0;i<9;i++)same(product.data_read<float>()[i],float(5*(1+i/3)*(1+i%3)));
}
}
int main() {
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession session;
#endif
    AutoGrad::EnableGrad=true;
    AllocatorManager::getInstance().registerAllocator(DeviceType::kCPU,std::make_shared<Dirty>());
    for(int op=0;op<=Matmul;op++)for(int mask=1;mask<=3;mask++)test(op,mask);
    saved();
    dirty();
    printf("PASS 33 binary masks, full/direct VJP, retain, deferred lifetime, dirty buffers. Tensor=%zu Node=%zu Meta=%zu\n",
           sizeof(Tensor),sizeof(Node),sizeof(AutogradMeta));
}
