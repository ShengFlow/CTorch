#include "Tensor.h"
#include "CtorchScheduler.h"
#include "C3/C3Cleanup.h"
#include "C3/C3HotPathManager.h"
#include "C3/C3RuntimeStats.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <future>
#include <string_view>
#include <thread>

namespace ct::c3::testing { extern std::atomic<void (*)()> beforeAsyncBuild; }

namespace {
std::atomic<bool> release_builds{false};
std::atomic<unsigned> entered{0};
void holdBuild() {
    entered.fetch_add(1);
    release_builds.wait(false);
}
struct Gate {
    Gate() { ct::c3::testing::beforeAsyncBuild.store(holdBuild); }
    static void open() {
        ct::c3::testing::beforeAsyncBuild.store(nullptr);
        release_builds.store(true);
        release_builds.notify_all();
    }
    ~Gate(){open();}
};
}
int main(int argc,char**argv) {
    using namespace ct;
    using namespace ct::c3;
    using namespace std::chrono_literals;
    if(argc!=2)return 2;
    const bool local=std::string_view(argv[1])=="local";
    ProcessSession session;
    auto& engine=C3Engine::getInstance();
    auto& manager=C3HotPathManager::instance();
    auto cfg=manager.getConfig();
    cfg.hot_threshold=1;
    cfg.cooldown_sec=0;
    cfg.compile_timeout_ms=local?40:0;
    manager.configure(cfg);
    const uint32_t default_ms=local?0:40;
    engine.setCompileTimeoutMs(default_ms);
    runtime::reset();
    Gate gate;
    // Both real tiers must enter compilation. The direct request is for an
    // unrelated graph and must keep the engine's policy even as jobs overlap.
    manager.recordCall(op::MatMul,DeviceType::kCPU,{13,17},{17,19});
    if(engine.getCompileTimeoutMs()!=default_ms)return 3;
    Graph g;
    auto d=TensorDesc::fromShape({41});
    auto x=g.addInput(d);
    g.markOutput(g.addNode(ct::c3::ReLUNode{d},{x},d));
    CompileOptions opts;
    auto direct=engine.compileAsync(g,opts);
    auto joined=engine.compileAsync(g,opts);
    const unsigned expected=local?2:1;
    const auto until=std::chrono::steady_clock::now()+10s;
    while((entered.load()<3 || runtime::snapshot().timeouts<expected) &&
          std::chrono::steady_clock::now()<until)std::this_thread::yield();
    auto held=runtime::snapshot();
    if(held.timeouts!=expected || entered.load()!=3 || held.compile_deduplicated!=1)return 4;
    if(local) {
        if(direct.wait_for(0ms)!=std::future_status::timeout)return 5;
    } else {
        if(direct.wait_for(3s)!=std::future_status::ready || direct.get() || joined.get())return 6;
    }
    Gate::open();
    auto result=direct.get();
    if(bool(result)!=local || joined.get()!=result)return 7;
    manager.waitForPendingCompiles();
    auto s=runtime::snapshot();
    if(s.timeouts!=expected || engine.getCompileTimeoutMs()!=default_ms)return 8;
    if(!local && !s.hot_swaps)return 9;
    if(local && s.hot_swaps)return 10;
    std::printf("PASS engine_ms=%u hot_ms=%u workers=%u timeouts=%zu installs=%zu joined=%zu\n",
                default_ms,cfg.compile_timeout_ms,entered.load(),size_t(s.timeouts),
                size_t(s.hot_swaps),size_t(s.compile_deduplicated));
}
