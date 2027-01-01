#include "Tensor.h"
#include "AutoGrad.h"
#include "C3/C3Cleanup.h"
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <vector>
#include <atomic>
#include <chrono>
#include <bit>
#include <cstdint>
namespace ct::c3::automatic { extern thread_local size_t preCaptureBypassCount; }
int main(){
 ct::c3::ProcessSession session;AutoGrad::EnableGrad=false;
 Tensor x(ShapeTag{},{8,16},DType::kFloat,DeviceType::kCPU);
 for(size_t i=0;i<x.numel();++i)x.data_write<float>()[i]=.1f;
 auto stale=x.clone();bool inject=std::getenv("CT04_TEST_STALE")!=nullptr;
 auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(20);
 for(int step=0;step<12000 || (ct::c3::automatic::preCaptureBypassCount==0 && std::chrono::steady_clock::now()<deadline);++step){
  for(size_t i=0;i<x.numel();++i)x.data_write<float>()[i]=float((step*11+i*7)%51)*.02f-.5f;
  const Tensor& input=(inject && ct::c3::automatic::preCaptureBypassCount)?stale:x;
  auto y=(input*2.f+.25f).tanh();const float* out=y.data_read<float>();
  for(size_t i=0;i<x.numel();++i){float ref=std::tanh(x.data_read<float>()[i]*2.f+.25f);if(std::abs(out[i]-ref)>1e-5f)throw std::runtime_error("stale or invalid output");}
  if(step%64==0)std::this_thread::yield();
 }
 if(!ct::c3::automatic::preCaptureBypassCount)throw std::runtime_error("precapture bypass was not exercised");
 x.data_write<float>()[1]=std::bit_cast<float>(uint32_t(0x7fc00000));
 x.data_write<float>()[2]=std::bit_cast<float>(uint32_t(0x7f800000));
 x.data_write<float>()[3]=std::bit_cast<float>(uint32_t(0xff800000));
 auto special=(x*2.f+.25f).tanh();auto* sp=special.data_read<float>();auto bits=std::bit_cast<uint32_t>(sp[1]);
 if((bits&0x7f800000u)!=0x7f800000u || !(bits&0x7fffffu) || sp[2]!=1.f || sp[3]!=-1.f)throw std::runtime_error("nonfinite output");
 // Different shapes and threads must not reuse another signature's values.
 std::atomic<int> errors{0};std::vector<std::thread> workers;
 for(int worker=0;worker<2;++worker)workers.emplace_back([&,worker]{
  for(int iter=0;iter<400;++iter){size_t width=8+size_t((iter+worker)%7);
   Tensor t(ShapeTag{},{8,width},DType::kFloat,DeviceType::kCPU);
   for(size_t j=0;j<t.numel();++j)t.data_write<float>()[j]=float((j+iter+worker)%19)*.0625f-.4f;
   auto y=(t*2.f+.25f).tanh();const float* d=y.data_read<float>();
   for(size_t j=0;j<t.numel();++j)if(std::abs(d[j]-std::tanh(t.data_read<float>()[j]*2.f+.25f))>1e-5f)++errors;
  }
 });
 for(auto& worker:workers)worker.join();if(errors.load())throw std::runtime_error("dynamic shape/concurrency mismatch");
 // A bypassed result may be aliased and changed before a later operation.
 Tensor z(ShapeTag{},{8,16},DType::kFloat,DeviceType::kCPU);for(size_t i=0;i<z.numel();++i)z.data_write<float>()[i]=.125f;
 auto a=z*2.f;auto alias=a.shallow();auto b=a+.25f;alias.data_write<float>()[0]=4.f;
 if(std::abs(b.data_read<float>()[0]-.5f)>1e-6f)throw std::runtime_error("snapshot/alias semantics");
 auto view=b.transpose(0,1);if(std::abs(view.data_read<float>()[0]-.5f)>1e-6f)throw std::runtime_error("view semantics");
 AutoGrad::EnableGrad=true;z.requires_grad(true);auto loss=(z*z).sum();AutoGrad::backward(loss.getRelatedNode(),false);
 for(size_t i=0;i<z.numel();++i)if(std::abs(z.grad().data_read<float>()[i]-.25f)>1e-6f)throw std::runtime_error("training mode");
 puts("precapture guard PASS");
}
