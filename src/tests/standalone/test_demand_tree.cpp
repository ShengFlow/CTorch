#include "../../AutoGrad/GradientDemand.h"
#include "Tensor.h"
#include "AutoGrad.h"
#include <algorithm>
#include <bit>
#include <vector>
#include <cstdio>
#include <cmath>
#include <stdexcept>
#include <string>
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#include "C3/C3BackwardCapture.h"
#include "C3/C3Config.h"
#endif
namespace {
using V=std::vector<double>;
double worst=0;
size_t compared=0;
void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void close(float value,double expected) {
    check((std::bit_cast<unsigned>(value)&0x7f800000u)!=0x7f800000u,"nonfinite");
    double err=std::abs(double(value)-expected);
    if(err>2e-5) {
        std::fprintf(stderr,"got %.9g expected %.12g err %.3g\n",value,expected,err);
        throw std::runtime_error("gradient mismatch");
    }
    worst=std::max(worst,err);
    ++compared;
}
V fill(Tensor& t,int seed,bool train) {
    V v(t.numel());
    auto p=t.data_write<float>();
    for(size_t i=0;i<v.size();i++)
        v[i]=p[i]=float(int((17*i+i/11+19*seed)%43)-21)/256.f;
    t.requires_grad(train);
    return v;
}
void gradient(Tensor& x,const V& ref,bool enabled,int times=1){
    auto p=x.grad_ptr();
    check(bool(p)==enabled,"wrong active leaf");
    if(p) for(size_t i=0;i<ref.size();++i)close(p[i],times*ref[i]);
}
V mm(const V& a,const V& b,size_t d,bool ta=false,bool tb=false) {
    V y(d*d);
    for(size_t i=0;i<d;++i)for(size_t k=0;k<d;++k)for(size_t j=0;j<d;++j)
        y[i*d+j]+=a[ta?k*d+i:i*d+k]*b[tb?j*d+k:k*d+j];
    return y;
}
// Same node types and square shapes, opposite parent edges. Only the topology
// and the demand distinguish these plans. Change data on every invocation.
void chain(size_t d,int mask,bool flip,int seed,bool retain) {
    std::vector<size_t> dims{d,d};
    Tensor x(ShapeTag{},dims),w(ShapeTag{},dims),b(ShapeTag{},dims),q(ShapeTag{},dims),u(ShapeTag{},dims);
    V X=fill(x,seed,mask&1),W=fill(w,seed+1,mask&2),B=fill(b,seed+2,mask&4),
      Q=fill(q,seed+3,mask&8),U=fill(u,seed+4,false);
    auto h=(x.matmul(w)+b).tanh();
    auto y=flip?q.matmul(h):h.matmul(q);
    auto loss=(y*u).sum();
    V H=mm(X,W,d);
    for(size_t i=0;i<d*d;++i)H[i]=std::tanh(H[i]+B[i]);
    V Y=flip?mm(Q,H,d):mm(H,Q,d);
    auto yp=y.data_read<float>();
    for(size_t i=0;i<d*d;++i)close(yp[i],Y[i]);
    V dH=flip?mm(Q,U,d,true,false):mm(U,Q,d,false,true);
    V dQ=flip?mm(U,H,d,false,true):mm(H,U,d,true,false);
    for(size_t i=0;i<d*d;++i)dH[i]*=1-H[i]*H[i];
    V dW=mm(X,dH,d,true,false),dX=mm(dH,W,d,false,true);
    for(int round=1;round<=(retain?2:1);++round) {
        AutoGrad::backward(loss.getRelatedNode(),retain && round==1);
        gradient(x,dX,mask&1,round);gradient(w,dW,mask&2,round);
        gradient(b,dH,mask&4,round);gradient(q,dQ,mask&8,round);
    }
}
void fanout(size_t d) {
    std::vector<size_t> dims{d,d};
    Tensor x(ShapeTag{},dims),w(ShapeTag{},dims),u(ShapeTag{},dims);
    V X=fill(x,18,true),W=fill(w,5,true),U=fill(u,9,false);
    auto h=x.matmul(w);
    auto y=(h+h).tanh();
    auto loss=(y*u).sum();
    AutoGrad::backward(loss.getRelatedNode(),false);
    V z=mm(X,W,d);
    for(size_t i=0;i<d*d;++i){double a=std::tanh(2*z[i]);U[i]*=2*(1-a*a);}
    gradient(x,mm(U,W,d,false,true),true);gradient(w,mm(X,U,d,true,false),true);
}
#ifndef CT_DISABLE_C3
void indexed() {
    auto& cap=ct::c3::C3BackwardCapture::getInstance();
    constexpr size_t d=37;
    std::vector<size_t> dims{d,d};
    Tensor x(ShapeTag{},dims),w(ShapeTag{},dims),g(ShapeTag{},dims);
    auto X=fill(x,3,false),W=fill(w,4,true),G=fill(g,7,false);
    auto y=x.matmul(w);
    auto n=y.getRelatedNode();
    auto before=cap.getStats();
    auto r=cap.tryEngineBackward(n.get(),g,n->getInputs());
    check(r && r->size()==2 && (*r)[0].storage().empty(),"inactive slot materialized");
    auto after=cap.getStats();
    check(after.compile_count==before.compile_count+1,"expected one live compile");
    auto all=cap.tryExecuteBackward(n.get(),g,n->getInputs());
    check(all && all->size()==2,"direct caller missing slot");
    auto dx=mm(G,W,d,false,true),dw=mm(X,G,d,true,false);
    for(size_t i=0;i<d*d;++i) {
        close((*all)[0].data_read<float>()[i],dx[i]);
        close((*all)[1].data_read<float>()[i],dw[i]);
        close((*r)[1].data_read<float>()[i],dw[i]);
    }
    check(!cap.tryEngineBackward(n.get(),g.reshapeNoGrad({d*d}),n->getInputs()),"shape guard");
    auto strided=g.transposeNoGrad(0,1);
    check(!cap.tryEngineBackward(n.get(),strided,n->getInputs()),"stride guard");
    Tensor dbl(ShapeTag{},dims,DType::kDouble);
    check(!cap.tryEngineBackward(n.get(),dbl,n->getInputs()),"dtype guard");
    cap.clearCallScopedState();
}
#endif
}
struct Partial final:Node {
    using Node::Node;
    std::vector<GradPack> backward(const std::vector<Tensor>&) override {
        std::vector<GradPack> result;
        ct::autograd::detail::emit(*this,result,0,Tensor(2.f));
        throw std::domain_error("injected after first gradient");
    }
};
static void exceptionTest() {
    std::weak_ptr<Node> target;
    {
        Tensor x(3.f);
        x.requires_grad(true);
        auto leaf=x.getRelatedNode();
        check(bool(leaf),"missing leaf");
        target=leaf;
        auto root=std::make_shared<Partial>(std::vector<std::shared_ptr<Node>>{leaf},std::vector<Tensor>{});
        try { AutoGrad::backward(root,false); check(false,"expected exception"); }
        catch(const std::domain_error&) {}
        check(!ct::autograd::detail::destination && !ct::autograd::detail::demandOwner,"scope leak");
        check(x.grad().item<float>()==0,"published partial gradient");
    }
    check(target.expired(),"scratch retains leaf");
}
static void reductions() {
    for (size_t cols:{3u,4u,5u,17u,128u,257u}) {
        for (size_t rows:{1u,7u,53u}) {
            Tensor full(ShapeTag{},std::vector<size_t>{3,rows,cols});
            auto values=fill(full,13,false);
            auto x=full.sliceNoGrad(0,1,2);
            auto dense=x.contiguous();
            check(!dense.storage_offset(),"materialization offset");
            for(size_t i=0;i<dense.numel();++i)
                close(dense.data_read<float>()[i],values[rows*cols+i]);
            dense.data_write<float>()[0]+=1.f;
            close(x.data_read<float>()[0],values[rows*cols]);
            for (bool view:{false,true}) {
                auto y=view ? x.transposeNoGrad(0,1).sum(0,false) : x.sum(-2,false);
                for (size_t i=0;i<2;++i) for(size_t k=0;k<cols;++k) {
                    double ref=0;
                    for(size_t j=0;j<rows;++j) ref+=values[((i+1)*rows+j)*cols+k];
                    close(y.data_read<float>()[i*cols+k],ref);
                }
            }
        }
    }
    Tensor empty(ShapeTag{},std::vector<size_t>{2,0,9});
    auto z=empty.sum(1,false);
    check(z.numel()==18,"empty reduction shape");
    for(size_t i=0;i<z.numel();++i) close(z.data_read<float>()[i],0.);
}
int main() {
    AutoGrad::EnableGrad=true;
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession session;
    indexed();
    auto& cap=ct::c3::C3BackwardCapture::getInstance();
#endif
    exceptionTest();
    reductions();
    for(int pass=0;pass<3;pass++) {
        for(int mask:{2,15,1,10,3,14,9,5,6,7})for(bool flip:{false,true}) {
            std::fprintf(stderr,"pass %d mask %d flip %d\n",pass,mask,int(flip));
#ifndef CT_DISABLE_C3
            auto hits=cap.getStats().mimo_hit_count;
#endif
            chain(40,mask,flip,13*pass+mask+flip,pass==2);
#ifndef CT_DISABLE_C3
            if(pass && ct::c3::mimoGenericEnabled())
                check(cap.getStats().mimo_hit_count>hits,"no compiled fusion hit");
#endif
        }
        chain(36,2,false,pass+21,false);
        fanout(40);
#ifndef CT_DISABLE_C3
        cap.waitForPendingCompiles(); // separate cold/warm assertions only
        auto s=cap.getStats();
        std::fprintf(stderr,"pass %d compiled %zu fused %zu phase1 %zu\n",pass,s.mimo_compile_count,s.mimo_hit_count,s.cache_hit_count);
#endif
    }
    std::printf("PASS demand_tree checked=%zu worst_abs=%.12g\n",compared,worst);
}
