/**
 * @file bench_rk4_adjoint.cpp
 * @brief CT-PERF-04：专用 RK4 伴随算子的训练基准
 *
 * 计时口径（重要）
 * ----------------
 * 论文 §5.7 明确指出：C3 的异步后台编译线程会争用 CPU，
 * **训练循环内的单步计时不可靠**，应采用 Epoch 级累计计时。
 * 因此本基准报告 N 次完整训练步的**累计总耗时**，不报单步均值。
 *
 * 对比对象
 * --------
 * 本程序只测专用算子自身。PyTorch / CTorch eager 的对照由外部脚本完成。
 *
 * 用法：./bench_rk4_adjoint <system> <iters>
 */

#include "ode/rk4_adjoint.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ct::ode;

// ---- 复用验证文件里的三个系统 ----
#define main test_main_unused
#include "test_rk4_adjoint.cpp"
#undef main

namespace {

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

/**
 * @brief 跑 iters 次完整训练步（前向+伴随反向+SGD 更新），返回累计毫秒
 *
 * 用 double 跑是为了排除浮点误差影响；实际部署可用 float 版本。
 */
template <typename Dyn>
double bench(std::size_t n, std::size_t p, std::size_t m, std::size_t steps,
             double h, std::vector<double> z0, std::vector<double> par,
             std::vector<double> u, std::vector<double> w,
             int iters, double lr) {
    std::vector<double> traj, gpar, gz0;
    std::vector<double> dL_dzT(n);
    for (std::size_t i = 0; i < n; ++i) dL_dzT[i] = w[i];

    double t0 = now_ms();
    for (int it = 0; it < iters; ++it) {
        RK4Adjoint<Dyn, double>::forward_backward(z0.data(), par.data(), u.data(),
                                                  steps, h, n, p, m, dL_dzT.data(),
                                                  traj, gpar, gz0);
        for (std::size_t k = 0; k < p; ++k) par[k] -= lr * gpar[k];
    }
    return now_ms() - t0;
}

}  // namespace

int main(int argc, char **argv) {
    const char *sys = (argc > 1) ? argv[1] : "linear";
    const int iters = (argc > 2) ? std::atoi(argv[2]) : 100;

    const std::size_t steps = 200;
    const double h = 0.05;

    double ms = 0.0;
    std::size_t n = 1, p = 1, m = 1;
    std::vector<double> z0, par, u(steps, 1.0), w;

    if (std::strcmp(sys, "linear") == 0) {
        n = 1; p = 1; z0 = {1.0}; par = {1.5}; w = {1.0};
        ms = bench<LinearDyn>(n, p, m, steps, h, z0, par, u, w, iters, 0.01);
    } else if (std::strcmp(sys, "bistable") == 0) {
        n = 1; p = 2; z0 = {0.7}; par = {1.0, 2.0}; w = {1.0};
        for (auto &v : u) v = 0.05;
        ms = bench<BistableDyn>(n, p, m, steps, h, z0, par, u, w, iters, 0.01);
    } else if (std::strcmp(sys, "homeostasis") == 0) {
        n = 3; p = 3; z0 = {0.2, 0.0, 0.1}; par = {1.0, 8.0, 1.5}; w = {1.0, 0.0, 0.0};
        for (auto &v : u) v = 0.4;
        ms = bench<HomeostasisDyn>(n, p, m, steps, h, z0, par, u, w, iters, 0.01);
    } else {
        std::fprintf(stderr, "unknown system: %s\n", sys);
        return 2;
    }

    std::printf("{\"impl\":\"ode_rk4_adjoint\",\"system\":\"%s\",\"n\":%zu,\"p\":%zu,"
                "\"steps\":%zu,\"iters\":%d,\"total_ms\":%.3f,\"per_iter_ms\":%.4f}\n",
                sys, n, p, steps, iters, ms, ms / iters);
    return 0;
}
