#include "AutoGrad.h"
#include <thread>
#include <barrier>
#include <cmath>
#include <cstdio>
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
static void check(bool ok){if(!ok)throw std::logic_error("gradient mismatch");}
struct Nested:Node {
 std::shared_ptr<Node> root;
 std::vector<GradPack> backward(const std::vector<Tensor>&) override {
  if (!root) throw std::domain_error("injected");
  AutoGrad::backward(root,false);return {};
 }
};
int main(){
#ifndef CT_DISABLE_C3
 ct::c3::ProcessSession session;
#endif
 for(bool fail:{true,false}){
  Tensor x(2.f),y(3.f),g(1.f);
  for(auto p:{&x,&y,&g})p->requires_grad(true);
  auto n=std::make_shared<Nested>(); g.setRelatedNode(n);
  auto b=(y*5.f).sum();if(!fail)n->root=b.getRelatedNode();
  auto a=(g+x).sum();
  try{AutoGrad::backward(a.getRelatedNode(),false);check(!fail);}
  catch(const std::domain_error&){check(fail);}
  check(x.grad().item<float>()==(fail?0.f:1.f));
  check(y.grad().item<float>()==(fail?0.f:5.f));
 }
 std::barrier start(4);
 std::vector<std::thread> v;
 for(int t=0;t<4;t++)v.emplace_back([&,t]{
  for(int i=0;i<100;i++){
   size_t size=i%2?16:2048;
   Tensor x(ShapeTag{},{size},DType::kFloat,DeviceType::kCPU);
   x.ones();x.requires_grad(true);
   auto a=x*float(t+1);auto dead=a*3.f;
   auto loss=(a*a+a).sum();
   start.arrive_and_wait();
   AutoGrad::backward(loss.getRelatedNode(),true);
   AutoGrad::backward(loss.getRelatedNode(),false);
   auto grad=x.grad();
   for(size_t j=0;j<size;j++)check(grad.data_read<float>()[j]==2*(t+1)*(2*(t+1)+1));
  }
 });
 for(auto& t:v)t.join();
 for(int depth:{6000,32,256}){
  Tensor x(1.f);x.requires_grad(true);auto y=x*1.f;
  for(int i=0;i<depth;i++)y=y+1.f;
  AutoGrad::backward(y.getRelatedNode(),false);check(x.grad().item<float>()==1.f);
 }
 puts("PASS nested, exception recovery, 4x100 independent DAGs x2, deep graph and reuse");
}
