#include "Tensor.h"
#include "CtorchScheduler.h"
#include "C3/C3Cleanup.h"
#include "C3/C3RuntimeStats.h"
#include <algorithm>
#include <future>
#include <stdexcept>

namespace ct::c3::testing {
extern std::atomic<void (*)()> beforeAsyncBuild;
}
namespace {
std::promise<void> release;
void holdBuild() { release.get_future().wait(); }
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
}

int main() {
    using namespace ct;
    using namespace ct::c3;
    // Always exercise codegen, even on a second invocation.
    setenv("C3_JIT_CACHE_DISABLE", "1", 1);
    auto& engine = C3Engine::getInstance();
    auto& scheduler = CtorchScheduler::getInstance();
    auto d = TensorDesc::fromShape({4});
    Graph g;
    auto x = g.addInput(d);
    g.markOutput(g.addNode(ct::c3::ReLUNode{d}, {x}, d));
    runtime::reset();
    CompileOptions opts;
    opts.hotpath_tier = 1;
    ct::c3::testing::beforeAsyncBuild.store(holdBuild);
    auto first = engine.compileAsync(g, opts);
    auto second = engine.compileAsync(g, opts);
    release.set_value();
    auto kernel = first.get();
    ct::c3::testing::beforeAsyncBuild.store(nullptr);
    check(kernel && kernel == second.get(), "shared result");
    check(engine.compileAsync(g, opts).get() == kernel, "cache reuse");
    auto s = runtime::snapshot();
    check(s.compile_requests == 3 && s.compile_deduplicated == 1 &&
          s.cache_hits == 1 && s.cache_misses == 2 && s.generated_kernels == 1 &&
          s.tier1_started == 1 && s.tier1_completed == 1, "compile accounting");

    opts.hotpath_tier = 2;
    Graph bad;
    bad.markOutput(bad.addInput(d)); // no compute node
    bool failed = false;
    try { failed = !engine.compileAsync(bad, opts).get(); }
    catch (const std::exception&) { failed = true; }
    s = runtime::snapshot();
    check(failed && s.compile_failed == 1 && s.tier2_failed == 1, "invalid graph");
    Tensor t(ShapeTag{}, {4});
    for (int i = 0; i < 4; ++i) t.data_write<float>()[i] = float(i - 2);
    auto out = scheduler.dispatch<op::ReLU>(t);
    s = runtime::snapshot();
    check(out.data_read<float>()[3] == 1 && s.eager_dispatches == 1 &&
          s.fallback_dispatches == 1, "uninstalled kernel fallback");
    runtime::reset();
    s = runtime::snapshot();
    check(!s.compile_requests && !s.compile_failed && !s.eager_dispatches &&
          !s.cache_hits && !s.compile_deduplicated, "reset");
    check(engine.compileAsync(g, opts).get() == kernel &&
          runtime::snapshot().cache_hits == 1, "reset preserves cache");
    // Positive control for the automatic W2 audit. Supply a complete
    // graph with a legal column bias directly to the existing lowering.
    Graph full;
    auto m = TensorDesc::fromShape({2, 4});
    auto w = TensorDesc::fromShape({4, 4});
    auto bias = TensorDesc::fromShape({1, 4});
    auto lhs = full.addInput(m);
    auto rhs = full.addInput(w);
    auto b = full.addInput(bias);
    auto mm = full.addNode(ct::c3::MatMulNode{m, w}, {lhs, rhs}, m);
    auto add = full.addNode(ct::c3::AddNode{m, bias}, {mm, b}, m);
    full.markOutput(full.addNode(ct::c3::TanhNode{m}, {add}, m));
    CompileOptions direct;
    direct.enable_fusion = false; // leave all three nodes visible to MLIR
    check(bool(engine.compile(full, direct)), "explicit graph compilation");
    s = runtime::snapshot();
    check(s.epilogues == 1 && s.fused_ops == 2, "MatMul + bias + Tanh epilogue");
    // Exercise the O4 dead-value pass on a real external BLAS declaration.
    // The 2x4 example above only reaches the inline matmul lowering.
    {
        Graph external;
        const auto square = TensorDesc::fromShape({16, 16});
        auto a = external.addInput(square);
        auto b = external.addInput(square);
        external.markOutput(external.addNode(ct::c3::MatMulNode{square, square}, {a, b}, square));
        CompileOptions extreme;
        extreme.opt_level = 4;
        extreme.enable_cache = false;
        auto compiled = engine.compile(external, extreme);
        check(compiled && compiled->optLevel() == 4, "O4 external matmul compilation");
        Tensor x(ShapeTag{}, {16, 16}), y(ShapeTag{}, {16, 16});
        std::fill_n(x.data_write<float>(), x.numel(), 0.5f);
        std::fill_n(y.data_write<float>(), y.numel(), 0.25f);
        auto output = compiled->execute({x, y});
        check(output.size() == 1 && output[0].sizes() == x.sizes(), "O4 matmul shape");
        auto values = output[0].data_read<float>();
        check(std::all_of(values, values + x.numel(), [](float v) { return v == 2.f; }),
              "O4 external matmul value");
    }
    shutdownAll();
    std::puts("C3 runtime stats PASS");
}
