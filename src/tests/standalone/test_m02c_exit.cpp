#include "Tensor.h"
#include "CtorchScheduler.h"
#include "C3/C3Cleanup.h"
#include "C3/C3RuntimeStats.h"
#include <barrier>
#include <cinttypes>
#include <thread>
#include <string>
#include <cstdio>
#include <stdexcept>

namespace ct::c3::testing {
extern std::atomic<void (*)(int)> onTierStart;
extern std::atomic<void (*)()> beforeUpgrade;
}
using namespace ct;
using namespace ct::c3;
namespace {
std::atomic<bool> entered{false}, resume{false}, upgrading{false}, publish{false};
void holdSecond(int tier) {
    if(tier!=2) return;
    entered.store(true);
    resume.wait(false);
}
void holdUpgrade() {
    upgrading.store(true);
    publish.wait(false);
}
struct Release {
    ~Release() {
        resume.store(true); resume.notify_all();
        publish.store(true); publish.notify_all();
    }
};
template<class P> void until(P predicate) {
    const auto limit=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    while(!predicate()) {
        if(std::chrono::steady_clock::now()>limit) throw std::runtime_error("stage timeout");
        std::this_thread::yield();
    }
}
void submit(size_t n) {
    auto& hot=C3HotPathManager::instance();
    for(int i=0;i<5;++i) hot.recordCall(op::Tanh,DeviceType::kCPU,{n});
}
int scenario(std::string mode) {
    ProcessSession session;
    Release release;
    if(mode=="idle") return 0;
    auto& engine=C3Engine::getInstance();
    if(mode=="failed") {
        Graph bad; bad.markOutput(bad.addInput(TensorDesc::fromShape({8})));
        CompileOptions opts;
        if(engine.compileAsync(bad,opts).get() || !runtime::snapshot().compile_failed) return 2;
    } else if(mode=="parallel") {
        std::barrier gate(4);
        std::vector<std::thread> workers;
        for(size_t i=0;i<4;++i) workers.emplace_back([&,i]{gate.arrive_and_wait(); submit(16+i);});
        for(auto& t:workers) t.join();
        if(runtime::snapshot().compile_requests<8) return 3;
    } else if(mode=="submitted") {
        submit(32);
        if(runtime::snapshot().compile_requests<2) return 4;
    } else {
        ct::c3::testing::onTierStart.store(holdSecond);
        if(mode=="swap") ct::c3::testing::beforeUpgrade.store(holdUpgrade);
        submit(32);
        until([]{return entered.load();});
        if(mode=="tier1" || mode=="swap") {
            until([]{auto s=runtime::snapshot(); return s.tier1_completed && s.hot_swaps;});
            if(mode=="swap") {
                resume.store(true); resume.notify_all();
                until([]{return upgrading.load();});
            }
        } else if(mode!="tier2") return 5;
    }
    auto s=runtime::snapshot();
    printf("EXIT %s requests=%" PRIu64 " tier1=%" PRIu64 " tier2_started=%" PRIu64
           " tier2_done=%" PRIu64 " upgrade=%d failed=%" PRIu64 "\n",
        mode.c_str(),s.compile_requests,s.tier1_completed,s.tier2_started,s.tier2_completed,
        int(upgrading.load()),s.compile_failed);
    fflush(stdout);
    return 0;
}
}
int main(int argc,char** argv) {
    if(argc!=2) return 1;
    int rc=scenario(argv[1]);
    auto s=runtime::snapshot();
    printf("DRAIN generated=%" PRIu64 " failures=%" PRIu64 " installs=%" PRIu64 "\n",
           s.generated_kernels,s.compile_failed,s.hot_swaps);
    if(s.generated_kernels+s.compile_failed!=s.compile_requests || s.timeouts) return 6;
    if(std::string(argv[1])=="swap" && s.hot_swaps!=2) return 7;
    return rc;
}
