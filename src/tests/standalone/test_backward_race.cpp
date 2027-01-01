#include "AutoGrad.h"
#include <thread>
#include <latch>
#include <cstdio>
#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
struct Gate:Node{
 std::latch entered{1},done{1};
 std::vector<GradPack> backward(const std::vector<Tensor>&) override{
  entered.count_down();done.wait();return {};
 }
};
int main(int argc,char**argv){
#ifndef CT_DISABLE_C3
 ct::c3::ProcessSession session;
#endif
 int failures=0,N=argc>1?atoi(argv[1]):1;
 for(int i=0;i<N;i++){
  Tensor g(1.f),x(3.f),y(4.f);
  x.requires_grad(true);y.requires_grad(true);g.requires_grad(true);
  auto gate=std::make_shared<Gate>();g.setRelatedNode(gate);
  auto a=(g+x).sum();auto b=(y*7.f).sum();
  std::thread t([&]{AutoGrad::backward(a.getRelatedNode(),false);});
  gate->entered.wait();
  AutoGrad::backward(b.getRelatedNode(),false);
  gate->done.count_down();t.join();
  float dx=x.grad().data_read<float>()[0],dy=y.grad().data_read<float>()[0];
  if(i==0)printf("dx=%g dy=%g expected 1 7\n",dx,dy);
  failures+=dx!=1||dy!=7;
 }
 printf("failures=%d/%d\n",failures,N);return failures!=0;
}
