/**
 * @file test_rk4_mlp.cpp
 * @brief 专用 MLP VJP 的正确性与性能验证
 *
 * 检验
 * ----
 * 1. 前向：与 PyTorch 同结构的 MLP 逐位对比（另见 test 脚本）
 * 2. 反向：对**全部参数**做中心差分校验
 * 3. 计时：一次完整训练步（前向 + 伴随反向）
 *
 * 动力学：dZ/dt = A·Z + MLP_θ(Z,u) + B·u，MLP 为两层 tanh。
 */

#include "ode/rk4_mlp.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <cstring>

using ct::ode::MLPDynamics;

namespace {

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

/// 单步 RK4 前向
void rk4_step(const MLPDynamics &dyn, const double *z, const double *par,
              const double *u, double h, double *znext) {
    const std::size_t n = dyn.n;
    std::vector<double> k1(n), k2(n), k3(n), k4(n), t(n);
    dyn.f(z, par, u, k1.data());
    for (std::size_t i = 0; i < n; ++i) t[i] = z[i] + 0.5 * h * k1[i];
    dyn.f(t.data(), par, u, k2.data());
    for (std::size_t i = 0; i < n; ++i) t[i] = z[i] + 0.5 * h * k2[i];
    dyn.f(t.data(), par, u, k3.data());
    for (std::size_t i = 0; i < n; ++i) t[i] = z[i] + h * k3[i];
    dyn.f(t.data(), par, u, k4.data());
    for (std::size_t i = 0; i < n; ++i)
        znext[i] = z[i] + (h / 6.0) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
}

/// 完整积分，保留轨迹
void integrate(const MLPDynamics &dyn, const double *z0, const double *par,
               const double *u_all, std::size_t steps, double h,
               std::vector<double> &traj) {
    const std::size_t n = dyn.n, m = dyn.m;
    traj.assign((steps + 1) * n, 0.0);
    std::vector<double> z(z0, z0 + n), zn(n);
    for (std::size_t i = 0; i < n; ++i) traj[i] = z[i];
    for (std::size_t s = 0; s < steps; ++s) {
        rk4_step(dyn, z.data(), par, u_all + s * m, h, zn.data());
        z.swap(zn);
        for (std::size_t i = 0; i < n; ++i) traj[(s + 1) * n + i] = z[i];
    }
}

/// 损失 = Σ_s w_s · z_s
double loss_of(const MLPDynamics &dyn, const double *z0, const double *par,
               const double *u_all, std::size_t steps, double h,
               const std::vector<double> &w) {
    std::vector<double> traj;
    integrate(dyn, z0, par, u_all, steps, h, traj);
    double L = 0.0;
    for (std::size_t i = 0; i < traj.size(); ++i) L += w[i] * traj[i];
    return L;
}

/**
 * @brief 伴随反向：用 MLPDynamics::vjp 走纯反向模式递推
 *
 * 与前向计算图严格对应：
 *   F = z + h/6(k1+2k2+2k3+k4)
 *   k1=f(z), z1=z+h/2·k1, k2=f(z1), z2=z+h/2·k2,
 *   k3=f(z2), z3=z+h·k3, k4=f(z3)
 */
void adjoint(const MLPDynamics &dyn, const std::vector<double> &par,
             const std::vector<double> &traj,
             const std::vector<double> &u_all, std::size_t steps, double h,
             const std::vector<double> &w,
             std::vector<double> &gpar, std::vector<double> &gz0) {
    const std::size_t n = dyn.n, m = dyn.m, npar = dyn.param_count();
    const double *parp = par.data();

    gpar.assign(npar, 0.0);
    std::vector<double> lam(n, 0.0);
    std::vector<double> dz(n), dk1(n), dk2(n), dk3(n), dk4(n), dbuf(n), dbufp(npar);
    std::vector<double> z1(n), z2(n), z3(n);

    // 内部辅助：对某个求值点做一次 vjp，把结果累加到 dk / gpar
    auto do_vjp = [&](const double *pos, const double *u, std::vector<double> &dk) {
        dyn.vjp(pos, parp, u, dk.data(), dbuf.data(), dbufp.data());
        for (std::size_t i = 0; i < n; ++i) dz[i] += dbuf[i];
        for (std::size_t k = 0; k < npar; ++k) gpar[k] += dbufp[k];
    };

    for (std::size_t s = steps + 1; s-- > 0;) {
        for (std::size_t i = 0; i < n; ++i) lam[i] += w[s * n + i];
        if (s == 0) break;

        const std::size_t st = s - 1;
        const double *zp = &traj[st * n];
        const double *u = &u_all[st * m];

        // 重算内部节点（也可由前向保存，这里为独立实现只依赖 f）
        dyn.f(zp, parp, u, dk1.data());         // 借用 dk1 当临时 k1
        for (std::size_t i = 0; i < n; ++i) z1[i] = zp[i] + 0.5 * h * dk1[i];
        dyn.f(z1.data(), parp, u, dk2.data());
        for (std::size_t i = 0; i < n; ++i) z2[i] = zp[i] + 0.5 * h * dk2[i];
        dyn.f(z2.data(), parp, u, dk3.data());
        for (std::size_t i = 0; i < n; ++i) z3[i] = zp[i] + h * dk3[i];

        // 反向清零
        std::fill(dz.begin(), dz.end(), 0.0);
        std::fill(dk1.begin(), dk1.end(), 0.0);
        std::fill(dk2.begin(), dk2.end(), 0.0);
        std::fill(dk3.begin(), dk3.end(), 0.0);
        std::fill(dk4.begin(), dk4.end(), 0.0);

        // F = z + h/6(k1+2k2+2k3+k4)
        for (std::size_t i = 0; i < n; ++i) {
            dz[i] += lam[i];
            dk1[i] = h / 6.0 * lam[i];
            dk2[i] = 2.0 * h / 6.0 * lam[i];
            dk3[i] = 2.0 * h / 6.0 * lam[i];
            dk4[i] = h / 6.0 * lam[i];
        }
        // k4=f(z3)；z3=z+h·k3
        do_vjp(z3.data(), u, dk4);
        for (std::size_t i = 0; i < n; ++i) dk3[i] += h * dbuf[i];
        // 注意：do_vjp 已把 dbuf 加进 dz，这里不能再加一次
        // k3=f(z2)；z2=z+h/2·k2
        do_vjp(z2.data(), u, dk3);
        for (std::size_t i = 0; i < n; ++i) dk2[i] += 0.5 * h * dbuf[i];
        // k2=f(z1)；z1=z+h/2·k1
        do_vjp(z1.data(), u, dk2);
        for (std::size_t i = 0; i < n; ++i) dk1[i] += 0.5 * h * dbuf[i];
        // k1=f(z)
        do_vjp(zp, u, dk1);

        lam = dz;
    }
    gz0 = lam;
}

}  // namespace

int main() {
    const std::size_t n = 3, m = 3, H = 48;
    const std::size_t steps = 200;
    const double h = 0.05;
    MLPDynamics dyn(n, m, H);
    const std::size_t npar = dyn.param_count();
    std::printf("MLP 动力学: n=%zu m=%zu H=%zu, 参数总数=%zu\n", n, m, H, npar);

    // 随机参数（固定种子）
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 0.3);
    std::vector<double> par(npar);
    for (auto &v : par) v = nd(rng);

    std::vector<double> z0 = {0.5, -0.3, 0.8};
    std::vector<double> u_all(steps * m);
    std::uniform_real_distribution<double> ud(-0.5, 0.5);
    for (auto &v : u_all) v = ud(rng);
    std::vector<double> w((steps + 1) * n);
    for (std::size_t s = 0; s <= steps; ++s)
        for (std::size_t i = 0; i < n; ++i) w[s * n + i] = 1.0 + 0.01 * double(s) + 0.1 * double(i);

    // 伴随梯度
    std::vector<double> traj, gpar, gz0;
    integrate(dyn, z0.data(), par.data(), u_all.data(), steps, h, traj);
    double L = 0.0;
    for (std::size_t i = 0; i < traj.size(); ++i) L += w[i] * traj[i];
    adjoint(dyn, par, traj, u_all, steps, h, w, gpar, gz0);

    // 有限差分校验（全部参数 + 初状态）
    const double eps = 1e-4;   // loss 量级 ~2600 时 1e-6 会被舍入误差主导（已用 eps 扫描确认）
    double max_rel = 0.0;
    std::size_t worst = 0;
    std::vector<double> p2 = par;
    for (std::size_t k = 0; k < npar; ++k) {
        p2 = par; p2[k] += eps;
        double lp = loss_of(dyn, z0.data(), p2.data(), u_all.data(), steps, h, w);
        p2[k] = par[k] - eps;
        double lm = loss_of(dyn, z0.data(), p2.data(), u_all.data(), steps, h, w);
        double fd = (lp - lm) / (2 * eps);
        double rel = std::abs(fd - gpar[k]) / (std::abs(fd) > 1e-9 ? std::abs(fd) : 1.0);
        if (rel > max_rel) { max_rel = rel; worst = k; }
    }
    for (std::size_t i = 0; i < n; ++i) {
        auto z = z0; z[i] += eps;
        double lp = loss_of(dyn, z.data(), par.data(), u_all.data(), steps, h, w);
        auto zm = z0; zm[i] -= eps;
        double lm = loss_of(dyn, zm.data(), par.data(), u_all.data(), steps, h, w);
        double fd = (lp - lm) / (2 * eps);
        double rel = std::abs(fd - gz0[i]) / (std::abs(fd) > 1e-9 ? std::abs(fd) : 1.0);
        max_rel = std::max(max_rel, rel);
    }

    // 分组定位误差来源
    {
        const char *names[] = {"W2","b2","W1","b1","A","B"};
        std::size_t offs[] = {dyn.off_W2(), dyn.off_b2(), dyn.off_W1(),
                              dyn.off_b1(), dyn.off_A(), dyn.off_B()};
        std::size_t sizes[] = {n*H, n, H*dyn.d, H, n*n, n*m};
        for (int gi = 0; gi < 6; ++gi) {
            double gmax = 0.0;
            for (std::size_t k = offs[gi]; k < offs[gi] + sizes[gi]; ++k) {
                p2 = par; p2[k] += eps;
                double lp = loss_of(dyn, z0.data(), p2.data(), u_all.data(), steps, h, w);
                p2[k] = par[k] - eps;
                double lm = loss_of(dyn, z0.data(), p2.data(), u_all.data(), steps, h, w);
                double fd = (lp - lm) / (2 * eps);
                double rel = std::abs(fd - gpar[k]) / (std::abs(fd) > 1e-9 ? std::abs(fd) : 1.0);
                gmax = std::max(gmax, rel);
            }
            std::printf("  %-3s max_rel = %.3e\n", names[gi], gmax);
        }
    }
    // eps 扫描：区分"公式错"与"有限差分噪声"
    // 若误差随 eps 减小先降后升 → 是差分噪声；若单调增 → 公式错
    std::printf("  eps 扫描（参数 #223）:\n");
    {
        const std::size_t k = 223;  // 上一轮最差的参数
        double fdv[4]; double epss[4] = {1e-4, 1e-5, 1e-6, 1e-7};
        for (int e = 0; e < 4; ++e) {
            double ee = epss[e];
            p2 = par; p2[k] += ee;
            double lp = loss_of(dyn, z0.data(), p2.data(), u_all.data(), steps, h, w);
            p2[k] = par[k] - ee;
            double lm = loss_of(dyn, z0.data(), p2.data(), u_all.data(), steps, h, w);
            fdv[e] = (lp - lm) / (2 * ee);
            double rel = std::abs(fdv[e] - gpar[k]) / (std::abs(fdv[e]) > 1e-9 ? std::abs(fdv[e]) : 1.0);
            std::printf("    eps=%.0e  fd=%.12f  伴随=%.12f  相对差=%.2e\n",
                        ee, fdv[e], gpar[k], rel);
        }
    }
    // 梯度覆盖检查：每个参数是否都收到非零梯度
    {
        std::size_t nz = 0, big = 0;
        for (std::size_t k = 0; k < npar; ++k) {
            if (std::abs(gpar[k]) > 1e-12) ++nz;
            if (std::abs(gpar[k]) > 1e-6) ++big;
        }
        std::printf("  梯度覆盖: %zu/%zu 参数非零, %zu 个量级 >1e-6\n", nz, npar, big);
        if (nz != npar) std::printf("  ⚠ 有参数梯度为零，需排查\n");
    }
    std::printf("loss = %.12f\n", L);
    std::printf("参数梯度最大相对差 = %.3e (最差参数 #%zu)  初状态梯度也一并校验\n",
                max_rel, worst);
    std::printf("%s\n", max_rel < 1e-6 ? "✅ MLP 融合 VJP 正确" : "❌ 不一致");

    // 计时：一次完整训练步 = 前向 + 伴随反向
    const int reps = 50;
    double t0 = now_ms();
    for (int r = 0; r < reps; ++r) {
        integrate(dyn, z0.data(), par.data(), u_all.data(), steps, h, traj);
        adjoint(dyn, par, traj, u_all, steps, h, w, gpar, gz0);
    }
    double ms = (now_ms() - t0) / reps;
    std::printf("一次训练步（%zu 步 RK4，%zu 参数）：%.4f ms\n", steps, npar, ms);
    return max_rel < 1e-6 ? 0 : 1;
}
