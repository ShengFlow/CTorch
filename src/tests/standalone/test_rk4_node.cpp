/**
 * @file test_rk4_node.cpp
 * @brief CT-PERF-05：验证 RK4 原生 AutoGrad 节点的梯度正确性
 *
 * 检验链：z0 / params (requires_grad) → ct::ode::rk4() → 轨迹张量
 *         → 加权求和 loss → loss.backward() → 读 z0.grad() / params.grad()
 *
 * 与有限差分（直接调同一前向）对比。
 * 注意：节点内部用 double 积分，输出张量是 float32，
 * 反向梯度会被截断到 float32，因此容差取 1e-4。
 */

#include "ode/rk4_node.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace ct;
using namespace ct::ode;

// ---- 复用三种动力学 ----
#define main test_main_unused
#include "test_rk4_adjoint.cpp"
#undef main

namespace {

/// 用同一 RK4 前向算 loss（double），用于有限差分基准
template <typename Dyn>
double loss_forward(std::size_t n, std::size_t p, std::size_t m, std::size_t steps,
                    double h, const std::vector<double> &z0,
                    const std::vector<double> &par, const std::vector<double> &u,
                    const std::vector<double> &w) {
    std::vector<double> traj;
    RK4Adjoint<Dyn, double>::forward(z0.data(), par.data(), u.data(),
                                     steps, h, n, p, m, true, traj);
    double L = 0.0;
    for (std::size_t s = 0; s <= steps; ++s)
        for (std::size_t i = 0; i < n; ++i) L += w[s * n + i] * traj[s * n + i];
    return L;
}

template <typename Dyn>
int check(const char *name, std::size_t n, std::size_t p, std::size_t m,
          std::size_t steps, double h, std::vector<double> z0v,
          std::vector<double> parv, std::vector<double> uv,
          std::vector<double> w) {
    // --- 构造输入张量 ---
    auto mk = [](const std::vector<double> &v) {
        Tensor t(ShapeTag{}, {v.size()}, DType::kFloat, DeviceType::kCPU);
        float *d = t.data_write<float>();
        for (std::size_t i = 0; i < v.size(); ++i) d[i] = static_cast<float>(v[i]);
        return t;
    };
    Tensor z0 = mk(z0v);
    z0.requires_grad(true);
    Tensor par = mk(parv);
    par.requires_grad(true);
    Tensor u = mk(uv);

    AutoGrad::EnableGrad = true;
    Tensor traj = rk4<Dyn>(z0, par, u, h, steps);

    // --- loss = Σ w·traj ---
    // 轨迹是二维 {(steps+1), n}，权重必须同形，不能是扁平一维（第一版因此报
    // CPU-SIMD Mul_Kernel 形状不兼容）
    Tensor wt(ShapeTag{}, {steps + 1, n}, DType::kFloat, DeviceType::kCPU);
    {
        float *d = wt.data_write<float>();
        for (std::size_t i = 0; i < (steps + 1) * n; ++i) d[i] = static_cast<float>(w[i]);
    }
    Tensor prod = traj * wt;
    Tensor loss = prod.sum();
    AutoGrad::backward(loss.getRelatedNode(), false);

    Tensor gz = z0.grad();
    Tensor gp = par.grad();
    const float *gzp = gz.data_read<float>();
    const float *gpp = gp.data_read<float>();

    // --- 有限差分基准 ---
    const double eps = 1e-6;
    double max_rel = 0.0;
    std::printf("  [%s] n=%zu p=%zu steps=%zu\n", name, n, p, steps);

    for (std::size_t i = 0; i < n; ++i) {
        auto zp = z0v; zp[i] += eps;
        auto zm = z0v; zm[i] -= eps;
        double fd = (loss_forward<Dyn>(n, p, m, steps, h, zp, parv, uv, w) -
                     loss_forward<Dyn>(n, p, m, steps, h, zm, parv, uv, w)) / (2 * eps);
        double ad = gzp[i];
        double rel = std::abs(fd - ad) / (std::abs(fd) > 1e-9 ? std::abs(fd) : 1.0);
        max_rel = std::max(max_rel, rel);
        std::printf("      dz0[%zu]   节点 %+.9f  差分 %+.9f  相对差 %.2e\n",
                    i, ad, fd, rel);
    }
    for (std::size_t k = 0; k < p; ++k) {
        auto pp = parv; pp[k] += eps;
        auto pm = parv; pm[k] -= eps;
        double fd = (loss_forward<Dyn>(n, p, m, steps, h, z0v, pp, uv, w) -
                     loss_forward<Dyn>(n, p, m, steps, h, z0v, pm, uv, w)) / (2 * eps);
        double ad = gpp[k];
        double rel = std::abs(fd - ad) / (std::abs(fd) > 1e-9 ? std::abs(fd) : 1.0);
        max_rel = std::max(max_rel, rel);
        std::printf("      dpar[%zu]  节点 %+.9f  差分 %+.9f  相对差 %.2e\n",
                    k, ad, fd, rel);
    }
    int rc = (max_rel < 1e-4) ? 0 : 1;
    std::printf("      → %s (max_rel=%.2e)\n", rc == 0 ? "PASS" : "FAIL", max_rel);
    return rc;
}

}  // namespace

int main() {
    int fail = 0;
    const std::size_t steps = 40;
    const double h = 0.05;
    std::printf("=== RK4 AutoGrad 节点梯度验证（float32 输出，容差 1e-4）===\n");

    // 1) 线性
    {
        std::size_t n = 1, p = 1, m = 1;
        std::vector<double> z0 = {1.0}, par = {1.5}, u(steps * m, 1.0), w((steps + 1) * n);
        for (std::size_t s = 0; s <= steps; ++s) w[s] = 1.0 + 0.01 * s;
        fail += check<LinearDyn>("linear", n, p, m, steps, h, z0, par, u, w);
    }
    // 2) 双稳态
    {
        std::size_t n = 1, p = 2, m = 1;
        std::vector<double> z0 = {0.7}, par = {1.0, 2.0}, u(steps * m, 0.05);
        std::vector<double> w((steps + 1) * n);
        for (std::size_t s = 0; s <= steps; ++s) w[s] = 1.0 + 0.01 * s;
        fail += check<BistableDyn>("bistable", n, p, m, steps, h, z0, par, u, w);
    }
    // 3) 内稳态
    {
        std::size_t n = 3, p = 3, m = 1;
        std::vector<double> z0 = {0.2, 0.0, 0.1}, par = {1.0, 8.0, 1.5};
        std::vector<double> u(steps * m, 0.4);
        std::vector<double> w((steps + 1) * n, 0.0);
        for (std::size_t s = 0; s <= steps; ++s) w[s * n] = 1.0 + 0.01 * s;  // 只对状态 0 加权
        fail += check<HomeostasisDyn>("homeostasis", n, p, m, steps, h, z0, par, u, w);
    }

    std::printf("\n%s\n", fail == 0 ? "✅ 节点梯度全部通过" : "❌ 存在不一致");
    return fail;
}
