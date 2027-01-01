#include "Tensor.h"
#include "AutoGrad.h"
#include <cstdio>
#include <cmath>
#include <stdexcept>
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
using namespace ct;
void check(bool ok){if(!ok)throw std::runtime_error("ownership regression");}
int main(){
#ifndef CT_DISABLE_C3
 ct::c3::ProcessSession session;
#endif
 AutoGrad::EnableGrad=true;
 Tensor x(ShapeTag{},{2,3},DType::kFloat,DeviceType::kCPU);
 Tensor c(ShapeTag{},{2,3},DType::kFloat,DeviceType::kCPU);
 c.ones(); x.requires_grad(true);
 auto leaf=x.getRelatedNode();
 for(int step=0;step<128;step++){
  x.zero_grad();
  for(int i=0;i<6;i++)x.data_write<float>()[i]=float(step%9+i)/32;
  Tensor loss;
  {
   auto v=AutoGrad::dispatch(x,x,op::Add);
   auto node=v.getRelatedNode();
   check(v.requires_grad() && node && node->getUpStreamNodes().size()==2);
   for(auto& n:node->getUpStreamNodes())check(n==leaf);
   auto u=v.tanh();
   loss=((u*u)+(v*c)).sum();
  }
  AutoGrad::backward(loss.getRelatedNode(),true);
  AutoGrad::backward(loss.getRelatedNode(),false);
  auto g=x.grad();
  for(int i=0;i<6;i++){
   double y=std::tanh(2.*x.data_read<float>()[i]);
   check(std::abs(g.data_read<float>()[i]-(4.+8.*y*(1.-y*y)))<1e-5);
  }
  check(!c.requires_grad()&&!c.getRelatedNode()&&x.getRelatedNode()==leaf);
 }
 puts("PASS duplicate upstream, inactive operand, destroyed temporaries, 128 rebuilds x two backwards");
}
