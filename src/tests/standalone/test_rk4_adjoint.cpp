/**
 * @file test_rk4_adjoint.cpp
 * @brief CT-PERF-04：模板化 RK4 伴随算子的正确性验证
 *
 * 对三种系统分别验证：
 *   1. 线性          dz/dt = -k z + u
 *   2. 双稳态        dz/dt = a z - b z³ + u
 *   3. 自适应内稳态   三状态耦合
 *
 * 判据：手推伴随梯度 vs 中心差分梯度，相对误差 < 1e-6（float64）
 *
 * 为什么用有限差分做基准
 * ----------------------
 * 这是独立于实现的外部检验：如果伴随公式写错，有限差分几乎必然先发现。
 * （在 Python 阶段已用 float64 自动微分验证到 3.75e-15，这里用 C++ 复验。）
 */

#include "ode/rk4_adjoint.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace ct::ode;

// ---------------------------------------------------------------- 系统定义

/// 1. 线性：dz/dt = -k z + u，n=1, p=1
struct LinearDyn {
    template <typename S>
    static void f(const S *z, const S *par, const S *u, S *dz,
                  std::size_t n, std::size_t p, std::size_t m) {
        (void)n; (void)p; (void)m;
        dz[0] = -par[0] * z[0] + u[0];
    }
    template <typename S>
    static void jac_x(const S *z, const S *par, const S *u, S *J,
                      std::size_t n, std::size_t p, std::size_t m) {
        (void)z; (void)u; (void)n; (void)p; (void)m;
        J[0] = -par[0];
    }
    template <typename S>
    static void jac_p(const S *z, const S *par, const S *u, S *J,
                      std::size_t n, std::size_t p, std::size_t m) {
        (void)par; (void)u; (void)n; (void)p; (void)m;
        J[0] = -z[0];
    }
};

/// 2. 双稳态：dz/dt = a z - b z³ + u，n=1, p=2
struct BistableDyn {
    template <typename S>
    static void f(const S *z, const S *par, const S *u, S *dz,
                  std::size_t n, std::size_t p, std::size_t m) {
        (void)n; (void)p; (void)m;
        dz[0] = par[0] * z[0] - par[1] * z[0] * z[0] * z[0] + u[0];
    }
    template <typename S>
    static void jac_x(const S *z, const S *par, const S *u, S *J,
                      std::size_t n, std::size_t p, std::size_t m) {
        (void)u; (void)n; (void)p; (void)m;
        J[0] = par[0] - S(3) * par[1] * z[0] * z[0];
    }
    template <typename S>
    static void jac_p(const S *z, const S *par, const S *u, S *J,
                      std::size_t n, std::size_t p, std::size_t m) {
        (void)par; (void)u; (void)n; (void)m;
        J[0] = z[0];                       // ∂f/∂a
        J[1 * n + 0] = -z[0] * z[0] * z[0];  // ∂f/∂b
    }
};

/// 3. 自适应内稳态：三状态，p=3（tau, tau_adapt, g）
struct HomeostasisDyn {
    static constexpr double kSetpoint = 0.5;
    static constexpr double kUp = 0.8;

    template <typename S>
    static void f(const S *z, const S *par, const S *u, S *dz,
                  std::size_t n, std::size_t p, std::size_t m) {
        (void)n; (void)p; (void)m;
        const S tau = par[0], tau_a = par[1], g = par[2];
        dz[0] = (S(kSetpoint) - z[0]) / tau + S(kUp) * u[0] + z[1];
        dz[1] = -(z[1] + g * (z[0] - S(kSetpoint))) / tau_a;
        dz[2] = S(-0.5) * z[2];
    }
    template <typename S>
    static void jac_x(const S *z, const S *par, const S *u, S *J,
                      std::size_t n, std::size_t p, std::size_t m) {
        (void)z; (void)u; (void)n; (void)p; (void)m;
        const S tau = par[0], tau_a = par[1], g = par[2];
        for (std::size_t i = 0; i < 9; ++i) J[i] = S(0);
        J[0 * 3 + 0] = -S(1) / tau;
        J[0 * 3 + 1] = S(1);
        J[1 * 3 + 0] = -g / tau_a;
        J[1 * 3 + 1] = -S(1) / tau_a;
        J[2 * 3 + 2] = S(-0.5);
    }
    template <typename S>
    static void jac_p(const S *z, const S *par, const S *u, S *J,
                      std::size_t n, std::size_t p, std::size_t m) {
        (void)u; (void)p; (void)m;
        const S tau = par[0], tau_a = par[1], g = par[2];
        for (std::size_t i = 0; i < 9; ++i) J[i] = S(0);
        // ∂f0/∂tau
        J[0 * n + 0] = -(S(kSetpoint) - z[0]) / (tau * tau);
        // ∂f1/∂tau_adapt
        J[1 * n + 1] = (z[1] + g * (z[0] - S(kSetpoint))) / (tau_a * tau_a);
        // ∂f1/∂g
        J[2 * n + 1] = -(z[0] - S(kSetpoint)) / tau_a;
    }
};

// ---------------------------------------------------------------- 通用验证

template <typename Dyn, typename S>
struct Case {
    std::size_t n, p, m, steps;
    S h;
    std::vector<S> z0, par, u;
    const char *name;
};

/// 损失 = sum_i w_i * zT_i，便于独立检验每个状态分量
template <typename Dyn, typename S>
int check(const Case<Dyn, S> &c, S w_default = S(1)) {
    const std::size_t n = c.n, p = c.p;

    // 权重：让每个 state 在损失里都有非零贡献
    std::vector<S> w(n);
    for (std::size_t i = 0; i < n; ++i) w[i] = w_default * S(1.0 + 0.3 * double(i));

    auto loss_of = [&](const std::vector<S> &par, std::vector<S> *traj_out) {
        std::vector<S> traj;
        RK4Adjoint<Dyn, S>::forward(c.z0.data(), par.data(), c.u.data(),
                                    c.steps, c.h, n, p, c.m, true, traj);
        S L = S(0);
        for (std::size_t i = 0; i < n; ++i) L += w[i] * traj[c.steps * n + i];
        if (traj_out) *traj_out = traj;
        return L;
    };

    std::vector<S> traj, grad_par, grad_z0;
    std::vector<S> dL_dzT(n);
    for (std::size_t i = 0; i < n; ++i) dL_dzT[i] = w[i];

    RK4Adjoint<Dyn, S>::forward_backward(c.z0.data(), c.par.data(), c.u.data(),
                                         c.steps, c.h, n, p, c.m, dL_dzT.data(),
                                         traj, grad_par, grad_z0);

    // 中心差分基准
    const S eps = S(1e-6);
    S max_rel = S(0);
    std::vector<S> par2 = c.par;
    std::printf("  [%s] n=%zu p=%zu steps=%zu\n", c.name, n, p, c.steps);
    for (std::size_t k = 0; k < p; ++k) {
        par2 = c.par;
        par2[k] = c.par[k] + eps;
        S lp = loss_of(par2, nullptr);
        par2[k] = c.par[k] - eps;
        S lm = loss_of(par2, nullptr);
        S fd = (lp - lm) / (S(2) * eps);
        S rel = std::abs(fd - grad_par[k]) /
                (std::abs(fd) > S(1e-12) ? std::abs(fd) : S(1));
        max_rel = std::max(max_rel, rel);
        std::printf("      par[%zu]  伴随 %+.12f  差分 %+.12f  相对差 %.2e\n",
                    k, double(grad_par[k]), double(fd), double(rel));
    }
    int rc = (double(max_rel) < 1e-6) ? 0 : 1;
    std::printf("      → %s (max_rel=%.2e)\n",
                rc == 0 ? "PASS" : "FAIL", double(max_rel));
    return rc;
}

int main() {
    int fail = 0;
    std::printf("=== 模板化 RK4 伴随验证（float64）===\n");

    // 1) 线性
    {
        Case<LinearDyn, double> c;
        c.n = 1; c.p = 1; c.m = 1; c.steps = 200; c.h = 0.05;
        c.z0 = {1.0}; c.par = {1.5};
        c.u.assign(c.steps * c.m, 1.0);
        c.name = "linear";
        fail += check<LinearDyn, double>(c);
    }
    // 2) 双稳态
    {
        Case<BistableDyn, double> c;
        c.n = 1; c.p = 2; c.m = 1; c.steps = 200; c.h = 0.05;
        c.z0 = {0.7}; c.par = {1.0, 2.0};
        c.u.assign(c.steps * c.m, 0.05);
        c.name = "bistable";
        fail += check<BistableDyn, double>(c);
    }
    // 3) 自适应内稳态
    {
        Case<HomeostasisDyn, double> c;
        c.n = 3; c.p = 3; c.m = 1; c.steps = 200; c.h = 0.05;
        c.z0 = {0.2, 0.0, 0.1};
        c.par = {1.0, 8.0, 1.5};
        c.u.assign(c.steps * c.m, 0.4);
        c.name = "homeostasis";
        fail += check<HomeostasisDyn, double>(c);
    }

    std::printf("\n%s\n", fail == 0 ? "✅ 三种系统全部通过"
                                    : "❌ 存在不一致，见上");
    return fail;
}
