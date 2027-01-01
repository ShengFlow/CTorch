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

    // 全部参数和初状态用同一个四阶中心差分。先对轨迹作差，避免
    // 两个大损失相减，再用 Richardson 外推消去二阶截断误差。
    // libstdc++ 的种子 42 在 A[2,2] 处二阶差分误差随步长减半而降至 1/4。
    constexpr double eps = 1e-4;
    auto p = par, z = z0;
    std::vector<double> plus, minus;
    auto central = [&](std::size_t k, double delta) {
        double &v = k < npar ? p[k] : z[k - npar];
        const double base = v;
        v = base + delta;
        integrate(dyn, z.data(), p.data(), u_all.data(), steps, h, plus);
        v = base - delta;
        integrate(dyn, z.data(), p.data(), u_all.data(), steps, h, minus);
        v = base;
        long double diff = 0;
        for (std::size_t i = 0; i < w.size(); ++i)
            diff += w[i] * (static_cast<long double>(plus[i]) - minus[i]);
        return static_cast<double>(diff / (2 * delta));
    };
    auto analytic = [&](std::size_t k) { return k < npar ? gpar[k] : gz0[k - npar]; };
    auto relative = [](double fd, double g) {
        return std::abs(fd - g) / (std::abs(fd) > 1e-9 ? std::abs(fd) : 1.0);
    };
    std::vector<double> errors(npar + n);
    for (std::size_t k = 0; k < errors.size(); ++k) {
        const double fine = central(k, eps);
        const double coarse = central(k, 2 * eps);
        const double fd = (4 * fine - coarse) / 3;
        errors[k] = relative(fd, analytic(k));
        if (!std::isfinite(L) || !std::isfinite(errors[k])) {
            std::fprintf(stderr, "Nonfinite loss or gradient at coordinate %zu\n", k);
            return 1;
        }
    }

    const char *names[] = {"W2","b2","W1","b1","A","B","z0"};
    const std::size_t offs[] = {dyn.off_W2(), dyn.off_b2(), dyn.off_W1(),
                                dyn.off_b1(), dyn.off_A(), dyn.off_B(), npar, npar + n};
    for (std::size_t gi = 0; gi < 7; ++gi) {
        const auto first = errors.begin() + offs[gi], last = errors.begin() + offs[gi + 1];
        std::printf("  %-3s max_rel = %.3e\n", names[gi], *std::max_element(first, last));
    }
    const auto it = std::max_element(errors.begin(), errors.end());
    const double max_rel = *it;
    const std::size_t worst = it - errors.begin();
    std::printf("  二阶差分扫描（%s #%zu）:\n", worst < npar ? "参数" : "初状态",
                worst < npar ? worst : worst - npar);
    for (double delta : {2 * eps, eps, eps / 2, eps / 4}) {
        const double fd = central(worst, delta);
        std::printf("    eps=%.2e  fd=%.12f  伴随=%.12f  相对差=%.2e\n",
                    delta, fd, analytic(worst), relative(fd, analytic(worst)));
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
    std::printf("参数与初状态梯度最大相对差 = %.3e (坐标 #%zu)\n",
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
