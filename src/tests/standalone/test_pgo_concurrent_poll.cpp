#include "CtorchScheduler.h"
#include "C3/C3Cleanup.h"
#include "C3/C3Engine.h"
#include "C3/PGOManager.h"
#include "AutoGrad.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <thread>
using namespace ct::c3;
int main(){
 ProcessSession session;AutoGrad::EnableGrad=false;
 auto d=TensorDesc::fromShape({4096});Graph graph;auto in=graph.addInput(d);
 graph.markOutput(graph.addNode(ct::c3::ReLUNode{d},{in},d));
 CompileOptions options;options.pgo_mode=true;options.enable_fusion=false;
 auto base=C3Engine::getInstance().compile(graph,options);
 auto kernel=std::dynamic_pointer_cast<PGOCompiledKernel>(base);
 if(!kernel)throw std::runtime_error("PGO wrapper unavailable");
 Tensor input(ShapeTag{},{4096},DType::kFloat,DeviceType::kCPU);
 for(size_t i=0;i<input.numel();++i)input.data_write<float>()[i]=float(i%13)-6;
 std::atomic<bool> stop{false};std::atomic<size_t> reads{0},seen_promoted{0};
 std::thread reader([&]{while(!stop.load(std::memory_order_acquire)){if(kernel->isPromoted())++seen_promoted;(void)kernel->o2Kernel();(void)kernel->ofastKernel();++reads;}});
 auto out=kernel->execute({input});if(out.size()!=1)throw std::runtime_error("missing output");
 auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(20);
 while(!kernel->ofastKernel() && std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
 bool promoted=bool(kernel->o2Kernel());stop.store(true,std::memory_order_release);reader.join();
 if(!promoted || !reads.load())throw std::runtime_error("no concurrent promotion observed");
 std::printf("PGO concurrent poll PASS reads=%zu\n",reads.load());
}
