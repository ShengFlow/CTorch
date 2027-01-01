#include "Tensor.h"
#include "AutoGrad.h"
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
#include <vector>
#include <cmath>
#include <stdexcept>
#include <cstdio>
using V=std::vector<size_t>;
void test(V a,V b,bool view) {
 Tensor x(ShapeTag{},a,DType::kFloat,DeviceType::kCPU);
 for(size_t i=0;i<x.numel();i++)x.data_write<float>()[i]=float(i*3+1);
 if(view)x=x.transpose(0,1);
 V src=x.shape();auto dense=x.contiguous();auto y=x.broadcast_to(b);
 size_t offset=b.size()-src.size();
 for(size_t i=0;i<y.numel();i++){
  size_t rem=i,idx=0,stride=1;
  for(size_t j=b.size();j-->0;){auto pos=rem%b[j];rem/=b[j];if(j>=offset){auto d=src[j-offset];idx+=(d==1?0:pos)*stride;stride*=d;}}
  if(y.data_read<float>()[i]!=dense.data_read<float>()[idx])throw std::runtime_error("broadcast oracle mismatch");
 }
}
int main(){
#ifndef CT_DISABLE_C3
 ct::c3::ProcessSession session;
#endif
 AutoGrad::EnableGrad=false;test({3},{8,3},false);test({1,3},{8,3},false);test({2,1,4},{2,8,4},false);test({1,1,1},{4,8,16},false);test({3,2},{4,2,3},true);test({2,1,3},{5,2,7,3},false);test({1},{3,0,4},false);
 for(size_t rank : {7u,8u,9u,16u}) {
    V a(rank,1), b(rank,1); a[0]=2; a[1]=3; b[0]=3; b[1]=2; b.back()=4;
    test(a,b,true);
    b.assign(rank,1); b[0]=2; b[rank-3]=2; b[rank-2]=5; b.back()=3;
    test({2,1,3},b,false);
 }
 puts("broadcast oracle PASS");}
