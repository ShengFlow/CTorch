/**
 * @file test_rk4_integration.cpp
 * @brief CT-PERF-06 验收：计算图组合测试 + 生命周期回归测试
 *
 * 测试 1 组合：Linear → RK4 → Linear → Loss
 *   验证梯度能穿过 RK4 节点在上下游网络层之间传播。
 *
 * 测试 2 生命周期：临时张量 / 张量拷贝 / 重复训练
 *   针对接入过程中出现过的 weak_ptr 失效问题做回归。
 */

#include "ode/rk4_node.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace ct;
using namespace ct::ode;

#define main test_main_unused
#include "test_rk4_adjoint.cpp"
#undef main

namespace {

int test_composition() {
    std::printf("[组合测试] Linear -> RK4 -> Linear -> Loss\n");
    AutoGrad::EnableGrad = true;
    const std::size_t steps = 20, n = 1;
    const double dt = 0.05;

    // 上游线性层：z0 = W1 * x
    Tensor x(ShapeTag{}, {1, 1}, DType::kFloat, DeviceType::kCPU);
    x.data_write<float>()[0] = 1.0f;
    Tensor W1(ShapeTag{}, {1, 1}, DType::kFloat, DeviceType::kCPU);
    W1.data_write<float>()[0] = 0.8f;
    W1.requires_grad(true);

    Tensor z0_2d = W1 * x;                       // 上游输出 {1,1}
    Tensor z0 = z0_2d.reshape(std::vector<size_t>{1});   // 摊平成 {1} 给 RK4

    Tensor par(ShapeTag{}, {1}, DType::kFloat, DeviceType::kCPU);
    par.data_write<float>()[0] = 1.5f;
    par.requires_grad(true);

    Tensor u(ShapeTag{}, {steps}, DType::kFloat, DeviceType::kCPU);
    for (std::size_t i = 0; i < steps; ++i) u.data_write<float>()[i] = 1.0f;

    Tensor traj = rk4<LinearDyn>(z0, par, u, dt, steps);   // {steps+1, 1}

    // 下游线性层：取末状态，乘 W2
    Tensor last = traj.slice(0, steps, 1);                 // {1,1}
    Tensor W2(ShapeTag{}, {1, 1}, DType::kFloat, DeviceType::kCPU);
    W2.data_write<float>()[0] = 2.0f;
    W2.requires_grad(true);
    Tensor out = W2 * last;
    Tensor loss = out.sum();
    AutoGrad::backward(loss.getRelatedNode(), false);

    Tensor g1 = W1.grad();
    Tensor g2 = W2.grad();
    Tensor gp = par.grad();
    float g1v = g1.data_read<float>()[0];
    float g2v = g2.data_read<float>()[0];
    float gpv = gp.numel() > 0 ? gp.data_read<float>()[0] : 0.0f;

    std::printf("   grad W1=%.9f  grad W2=%.9f  grad par=%.9f\n",
                double(g1v), double(g2v), double(gpv));
    bool ok = std::isfinite(g1v) && std::isfinite(g2v) && std::isfinite(gpv)
              && std::abs(g1v) > 1e-6f && std::abs(gpv) > 1e-6f;
    std::printf("   %s\n", ok ? "→ PASS（梯度穿过 RK4 到达上下游）" : "→ FAIL");
    return ok ? 0 : 1;
}

int test_lifecycle() {
    std::printf("[生命周期测试] 临时张量 / 拷贝 / 重复训练\n");
    AutoGrad::EnableGrad = true;
    const std::size_t steps = 30;
    const double dt = 0.05;
    std::vector<double> first_par;

    for (int round = 0; round < 3; ++round) {
        // 每轮都重新构造全部张量（模拟重复训练 / 临时对象）
        Tensor z0(ShapeTag{}, {1}, DType::kFloat, DeviceType::kCPU);
        z0.data_write<float>()[0] = 1.0f;
        z0.requires_grad(true);

        Tensor par(ShapeTag{}, {1}, DType::kFloat, DeviceType::kCPU);
        par.data_write<float>()[0] = 1.5f;
        par.requires_grad(true);

        Tensor u(ShapeTag{}, {steps}, DType::kFloat, DeviceType::kCPU);
        for (std::size_t i = 0; i < steps; ++i) u.data_write<float>()[i] = 1.0f;

        // 临时张量拷贝：从表达式直接传参，验证不再依赖调用方长期持有
        Tensor traj = rk4<LinearDyn>(z0, par, u, dt, steps);
        Tensor w(ShapeTag{}, {steps + 1, 1}, DType::kFloat, DeviceType::kCPU);
        for (std::size_t i = 0; i < steps + 1; ++i) w.data_write<float>()[i] = 1.0f;
        Tensor loss = (traj * w).sum();
        AutoGrad::backward(loss.getRelatedNode(), false);

        float p = par.grad().data_read<float>()[0];
        std::printf("   round %d: grad par = %.9f\n", round, double(p));
        if (round == 0) first_par.push_back(p);
        else if (std::abs(p - first_par[0]) > 1e-5) {
            std::printf("   → FAIL（重复训练结果不一致）\n");
            return 1;
        }
    }
    std::printf("   → PASS（三轮重复训练梯度一致，无 weak_ptr 崩溃）\n");
    return 0;
}

}  // namespace

int main() {
    int fail = 0;
    fail += test_composition();
    fail += test_lifecycle();
    std::printf("\n%s\n", fail == 0 ? "✅ 两项验收测试通过" : "❌ 存在失败项");
    return fail;
}
