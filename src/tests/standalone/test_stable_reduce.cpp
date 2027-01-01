#include "AutoGrad.h"
#include "Tensor.h"
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

using Shape=std::vector<size_t>;
static void check(bool ok,const char* message) { if (!ok) throw std::runtime_error(message); }

template<class T> constexpr auto type=std::is_same_v<T,float>?DType::kFloat:DType::kDouble;
template<class T> static void gradients() {
    AutoGrad::EnableGrad=true;
    for (bool avg:{false,true}) for (int mode=0;mode<5;++mode) {
        Tensor x(ShapeTag{},{7,11,13},type<T>);
        x.ones();
        x.requires_grad(true);
        const auto axes=mode==2?std::vector<int>{0,-1}:mode==3?std::vector<int>{1,2}:std::vector<int>{2,0,1};
        auto y=mode==0?(avg?x.mean():x.sum()):mode==1?(avg?x.mean(1,true):x.sum(1,true)):
               (avg?x.mean(axes,false):x.sum(axes,false));
        const size_t n=mode==1?11:mode==2?91:mode==3?143:1001;
        check(y.numel()==1001/n,"reduced shape");
        check(y.dtype()==type<T> && y.getRelatedNode(),"type and grad edge");
        for (size_t i=0;i<y.numel();++i) check(y.template data_read<T>()[i]==T(avg?1:n),"ones");
        AutoGrad::backward(y.getRelatedNode(),false);
        auto grad=x.grad();
        check(grad.dtype()==type<T> && grad.shape()==x.shape(),"gradient shape/type");
        for (size_t i=0;i<grad.numel();++i)
            check(std::abs(grad.template data_read<T>()[i]-(avg?T(1)/n:T(1)))<=std::numeric_limits<T>::epsilon(),"gradient value");
        std::printf("grad %zu avg=%d mode=%d PASS\n",sizeof(T),avg,mode);std::fflush(stdout);
    }
}

template<class T> static void numeric() {
    AutoGrad::EnableGrad=false;
    constexpr auto hi=std::numeric_limits<T>::max();
    Tensor x(ShapeTag{}, {1025,129},type<T>);
    auto* values=x.data_write<T>();
    std::fill_n(values,x.numel(),T(1));
    values[0]=hi;
    values[x.numel()-1]=-hi;
    check(x.sum().template data_read<T>()[0]==T(x.numel()-2),"catastrophic cancellation");
    check(x.mean().template data_read<T>()[0]==T(x.numel()-2)/T(x.numel()),"finite mean");
    auto y=x.transpose(0,1);
    check(y.sum().template data_read<T>()[0]==T(x.numel()-2),"strided sum");
    std::fill_n(values,x.numel(),hi);
    check(x.mean().template data_read<T>()[0]==hi,"overflow before division");
    values[0]=std::numeric_limits<T>::infinity();
    values[1]=-values[0];
    check(std::isnan(x.sum().template data_read<T>()[0]),"mixed infinity");
    Tensor z(ShapeTag{}, {2,3,2},type<T>);
    auto* a=z.data_write<T>();
    for (int i=0;i<3;++i){
        a[2*i]=hi;a[2*i+1]=i+1;a[6+2*i]=-hi;a[6+2*i+1]=2*(i+1);
    }
    const std::vector<int> axes{0,-1};
    auto sums=z.sum(axes),means=z.mean(axes,true);
    check(sums.shape()==Shape{3}&&means.shape()==Shape{1,3,1},"mixed axes shape");
    for (int i=0;i<3;++i){
        check(sums.template data_read<T>()[i]==T(3*(i+1)),"mixed axes sum");
        check(means.template data_read<T>()[i]==T(3*(i+1))/4,"mixed axes mean");
    }
    auto all=z.sum(std::vector<int>{-1,-3,1},true);
    check(all.shape()==Shape{1,1,1}&&all.template data_read<T>()[0]==18,"all axes");
}
static void weighted(){
    AutoGrad::EnableGrad=true;
    Tensor x(ShapeTag{},{5,7,13}),w(ShapeTag{},{7});
    x.ones();x.requires_grad(true);
    for(size_t i=0;i<7;++i)w.data_write<float>()[i]=float(i)-3.5f;
    auto loss=(x.mean(std::vector<int>{-1,0})*w).sum();
    AutoGrad::backward(loss.getRelatedNode(),false);
    auto g=x.grad();
    check(g.shape()==x.shape(),"weighted shape");
    for(size_t i=0;i<x.numel();++i)
        check(g.data_read<float>()[i]==w.data_read<float>()[i/13%7]/65,"weighted axis grad");
}
static void edge() {
    AutoGrad::EnableGrad=false;
    Tensor row(ShapeTag{},{5,0}),column(ShapeTag{},{0,4});
    check(row.sum().data_read<float>()[0]==0,"empty sum");
    check(row.mean().data_read<float>()[0]==0,"empty global mean");
    check(std::isnan(row.mean(1,true).data_read<float>()[0]),"legacy empty row mean");
    check(column.mean(0,true).data_read<float>()[0]==0,"legacy empty column mean");
    check(column.sum(0,true).data_read<float>()[0]==0,"legacy empty column sum");
    check(row.sum(0,true).numel()==0,"empty result");
    bool rejected=false;
    try {Tensor t(PlaceholderTag{},{SIZE_MAX,2}); (void)t.numel();}
    catch(const std::exception&) {rejected=true;}
    check(rejected,"numel overflow");
    Tensor t(ShapeTag{},{5,3});
    for(auto axes:{std::vector<int>{0,0},std::vector<int>{-1,1},std::vector<int>{2,0}}){
        rejected=false;
        try {(void)t.mean(axes,true);}catch(const std::exception&){rejected=true;}
        check(rejected,"invalid axes");
    }
}
int main(){
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession session;
#endif
    edge();numeric<float>();numeric<double>();gradients<float>();gradients<double>();weighted();
    std::puts("PASS stable reduction, multi-axis, f32/f64 and backward");
}
