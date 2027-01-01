#include "CtorchScheduler.h"
#include "C3/C3Cleanup.h"
#include "C3/C3Engine.h"
#include <cstdio>
#include <stdexcept>
using namespace ct::c3;
static std::shared_ptr<CompiledKernel> buildOne() {
 auto d=TensorDesc::fromShape({8});Graph g;auto x=g.addInput(d);
 g.markOutput(g.addNode(ct::c3::ReLUNode{d},{x},d));
 return C3Engine::getInstance().compileAsync(g,CompileOptions{}).get();
}
int main(){
 { ProcessSession session;if(!buildOne())throw std::runtime_error("first session did not compile"); }
 bool supported=false;
 try { ProcessSession session;supported=bool(buildOne()); }
 catch(const std::exception& e){std::printf("second session rejected: %s\n",e.what());}
 // Both a clean rejection and a successful restart are safe outcomes.
 std::printf("second session supported=%d\n",int(supported));
}
