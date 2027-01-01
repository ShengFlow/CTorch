#include "Tensor.h"
#include "AutoGrad.h"
#include "C3/C3Cleanup.h"
#include "C3/C3RuntimeStats.h"
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <cstdio>
#include <thread>
#include <chrono>
#include <cmath>
int main(){
 ct::c3::ProcessSession session;AutoGrad::EnableGrad=false;
 Tensor x(ShapeTag{},{8,16},DType::kFloat,DeviceType::kCPU);
 for(size_t i=0;i<x.numel();++i)x.data_write<float>()[i]=.125f;
 auto before=ct::c3::runtime::snapshot().region_dispatches;
 auto start=std::chrono::steady_clock::now();
 for(int i=0;ct::c3::runtime::snapshot().region_dispatches<before+20;i++){
  auto y=(x*2.f+.25f).tanh();(void)y.data_read<float>()[0];if(i%32==0)std::this_thread::yield();
  if(std::chrono::steady_clock::now()-start>std::chrono::seconds(20))break;
 }
 auto after=ct::c3::runtime::snapshot().region_dispatches;
 if(after<before+20)throw std::runtime_error("no compiled dispatch");
 // Reuse the same compiled signature with changing values. A cache that
 // accidentally binds an earlier tensor must fail this check.
 for (int round=0;round<12;++round) {
  for(size_t i=0;i<x.numel();++i)x.data_write<float>()[i]=float((i*7+round*11)%37)*.03125f-.5f;
  auto current=(x*2.f+.25f).tanh();const float* out=current.data_read<float>();
  for(size_t i=0;i<x.numel();++i) {
   float expected=std::tanh(x.data_read<float>()[i]*2.f+.25f);
   if(std::abs(out[i]-expected)>1e-5f)throw std::runtime_error("stale cached input");
  }
 }
 auto changed=ct::c3::runtime::snapshot().region_dispatches;
 if(changed<after+12)throw std::runtime_error("changed inputs did not use compiled region");
 x.data_write<float>()[17]=std::bit_cast<float>(uint32_t(0x7fc00000));
 x.data_write<float>()[18]=std::bit_cast<float>(uint32_t(0x7f800000));
 x.data_write<float>()[19]=std::bit_cast<float>(uint32_t(0xff800000));
 auto y=(x*2.f+.25f).tanh();auto bits=std::bit_cast<uint32_t>(y.data_read<float>()[17]);
 if((bits&0x7f800000u)!=0x7f800000u || !(bits&0x7fffffu))throw std::runtime_error("NaN not preserved after compilation");
 if(y.data_read<float>()[18]!=1.f || y.data_read<float>()[19]!=-1.f)throw std::runtime_error("infinite tanh mismatch after compilation");
 std::puts("PASS NaN and infinity after compilation");
}
