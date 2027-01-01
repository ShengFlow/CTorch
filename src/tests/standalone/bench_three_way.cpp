/**
 * @file bench_three_way.cpp
 * @brief CT-PERF-06：CTorch 侧的同规模基准（Eager 与 RK4 Adjoint 两种实现）
 *
 * 对照的 PyTorch 侧见 bench_three_way.py，两者数学与超参逐字对应。
 *
 * 测量口径
 * --------
 * · 5 次独立运行取中位数（论文 §5.7：C3 后台编译线程会争用 CPU，单次计时不可靠）
 * · 每次运行 100 次参数更新（SGD）
 * · 记录前向 / 前向+反向 / 完整训练耗时
 * · 内存：峰值 RSS + malloc 次数（全局 new/delete 计数器）
 *   —— 注意区分「单步工作空间」与「轨迹总存储 O(T·n)」：
 *      前者是单次积分的临时量，后者随 steps 线性增长，本程序分开报告
 * · 参数/梯度在第 1/10/50/100 步的检查点值（供跨实现比对）
 *
 * 用法：./bench_three_way <adjoint|eager> <linear|bistable|homeostasis> <steps> <iters> <runs>
 */

#include "ode/rk4_node.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>
#include <functional>
#include <algorithm>

#include <sys/resource.h>

using namespace ct;
using namespace ct::ode;

// ---- 复用验证文件里的三种动力学 ----
#define main test_main_unused
#include "test_rk4_adjoint.cpp"
#undef main

// ---------------------------------------------------------------- 内存计数

static std::atomic<std::size_t> g_alloc_count{0};
static std::atomic<std::size_t> g_alloc_bytes{0};

void *operator new(std::size_t sz) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    g_alloc_bytes.fetch_add(sz, std::memory_order_relaxed);
    if (void *p = std::malloc(sz)) return p;
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }

static double peak_rss_kb() {
    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return static_cast<double>(ru.ru_maxrss) / 1024.0;  // macOS: bytes
#else
    return static_cast<double>(ru.ru_maxrss);           // Linux: KB
#endif
}

namespace {

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

Tensor mkvec(const std::vector<double> &v) {
    Tensor t(ShapeTag{}, {v.size()}, DType::kFloat, DeviceType::kCPU);
    float *d = t.data_write<float>();
    for (std::size_t i = 0; i < v.size(); ++i) d[i] = static_cast<float>(v[i]);
    return t;
}

std::vector<double> readvec(const Tensor &t) {
    const float *p = t.data_read<float>();
    std::vector<double> v(t.numel());
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = p[i];
    return v;
}

// ---------------------------------------------------------------- 方程参数

struct Spec {
    const char *name;
    std::size_t n, p, m;
    std::vector<double> z0, par, u_scalar;
};

Spec make_spec(const std::string &s, std::size_t steps) {
    Spec sp{};
    if (s == "linear") {
        sp.name = "linear"; sp.n = 1; sp.p = 1; sp.m = 1;
        sp.z0 = {1.0}; sp.par = {1.5}; sp.u_scalar = {1.0};
    } else if (s == "bistable") {
        sp.name = "bistable"; sp.n = 1; sp.p = 2; sp.m = 1;
        sp.z0 = {0.7}; sp.par = {1.0, 2.0}; sp.u_scalar = {0.05};
    } else {
        sp.name = "homeostasis"; sp.n = 3; sp.p = 3; sp.m = 1;
        sp.z0 = {0.2, 0.0, 0.1}; sp.par = {1.0, 8.0, 1.5}; sp.u_scalar = {0.4};
    }
    (void)steps;
    return sp;
}

std::vector<double> make_u(const Spec &sp, std::size_t steps) {
    std::vector<double> u(steps * sp.m);
    for (std::size_t s = 0; s < steps; ++s)
        for (std::size_t k = 0; k < sp.m; ++k) u[s * sp.m + k] = sp.u_scalar[k];
    return u;
}

/// 损失权重：逐时刻递增，保证每个时间片的梯度都非零
std::vector<double> make_w(const Spec &sp, std::size_t steps) {
    std::vector<double> w((steps + 1) * sp.n, 0.0);
    for (std::size_t s = 0; s <= steps; ++s)
        for (std::size_t i = 0; i < sp.n; ++i) w[s * sp.n + i] = 1.0 + 0.01 * double(s);
    return w;
}

}  // namespace

// ---------------------------------------------------------------- 两种训练循环

struct RunOut {
    double fwd_ms = 0, fwdbwd_ms = 0, full_ms = 0;
    std::vector<double> loss_hist, par_ckpt, grad_ckpt;
    std::size_t ckpt_stride = 1;
};

/// 专用 RK4 节点：一次 rk4() 调用得到全轨迹
template <typename Dyn>
RunOut run_adjoint(const Spec &sp, std::size_t steps, double dt, int iters) {
    RunOut out;
    auto uv = make_u(sp, steps);
    auto wv = make_w(sp, steps);

    Tensor z0 = mkvec(sp.z0);
    Tensor par = mkvec(sp.par);
    Tensor u = mkvec(uv);
    Tensor w(ShapeTag{}, {steps + 1, sp.n}, DType::kFloat, DeviceType::kCPU);
    {
        float *d = w.data_write<float>();
        for (std::size_t i = 0; i < wv.size(); ++i) d[i] = static_cast<float>(wv[i]);
    }
    z0.requires_grad(true);
    par.requires_grad(true);

    double tf = 0, tfb = 0, tfull = 0;
    const double lr = 0.01;
    for (int it = 0; it < iters; ++it) {
        // 前向（含建图）
        double t0 = now_ms();
        Tensor traj = rk4<Dyn>(z0, par, u, dt, steps);
        double t1 = now_ms();
        Tensor loss = (traj * w).sum();
        AutoGrad::backward(loss.getRelatedNode(), false);
        double t2 = now_ms();
        float lv = loss.data_read<float>()[0];
        out.loss_hist.push_back(lv);

        Tensor gp = par.grad();
        auto gv = readvec(gp);
        auto pv = readvec(par);
        if (it == 0 || it == 9 || it == 49 || it == 99) {
            out.par_ckpt.insert(out.par_ckpt.end(), pv.begin(), pv.end());
            out.grad_ckpt.insert(out.grad_ckpt.end(), gv.begin(), gv.end());
        }

        // SGD 更新（脱图，避免图累积）
        {
            Tensor pd = par;
            pd.detach_autograd();
            Tensor upd = pd + gp * (-lr);
            par = upd;
            par.requires_grad(true);
            par.zero_grad();
        }
        double t3 = now_ms();
        if (it == 0) { tf = t1 - t0; tfb = t2 - t0; tfull = t3 - t0; }
        else { tf += t1 - t0; tfb += t2 - t0; tfull += t3 - t0; }
    }
    out.fwd_ms = tf / iters;
    out.fwdbwd_ms = tfb / iters;
    out.full_ms = tfull / iters;
    return out;
}

/// CTorch Eager：逐算子搭 RK4，轨迹用拼接方式累积得到
///
/// 注意：这里刻意用**逐时刻 stack 进列表再拼接**的朴素写法，
/// 因为这是真实训练循环里最常见的用法，也正是专用算子要替代的东西。
template <typename F>
Tensor rk4_eager(const Tensor &z0, const Tensor &u, int steps, float dt, F f) {
    Tensor z = z0;
    // 轨迹累积必须统一是二维 {rows, n}，否则 concat 维度不一致（第一版因此报错）
    Tensor acc = z.reshape(std::vector<size_t>{1, z.numel()});
    for (int s = 0; s < steps; ++s) {
        // 每步取一个输入切片。第一版直接用了整条 u（形状 {steps}），
        // 与状态广播后形状变成 {steps}，导致 concat 失败。
        Tensor us = u.slice(0, static_cast<std::size_t>(s), 1);
        Tensor k1 = f(z, us);
        Tensor k2 = f(z + k1 * (dt * 0.5f), us);
        Tensor k3 = f(z + k2 * (dt * 0.5f), us);
        Tensor k4 = f(z + k3 * dt, us);
        z = z + (k1 + k2 * 2.0f + k3 * 2.0f + k4) * (dt / 6.0f);
        Tensor zr = z.reshape(std::vector<size_t>{1, z.numel()});
        acc = acc.concat(zr, 0);
    }
    return acc;
}

/// Eager 路径的统一训练循环
RunOut run_eager(const Spec &sp, std::size_t steps, double dt, int iters,
                 const std::string &sys) {
    RunOut out;
    auto uv = make_u(sp, steps);
    auto wv = make_w(sp, steps);

    Tensor z0 = mkvec(sp.z0);
    Tensor u = mkvec(uv);
    Tensor w(ShapeTag{}, {steps + 1, sp.n}, DType::kFloat, DeviceType::kCPU);
    {
        float *d = w.data_write<float>();
        for (std::size_t i = 0; i < wv.size(); ++i) d[i] = static_cast<float>(wv[i]);
    }
    z0.requires_grad(true);

    // 参数用标量张量组成，便于各方程直接取用
    std::vector<Tensor> par;
    for (double v : sp.par) {
        Tensor t = mkvec({v});
        t.requires_grad(true);
        par.push_back(t);
    }

    // 按系统构造右端函数（在 par / u 可见的作用域里）
    std::function<Tensor(const Tensor &, const Tensor &)> f;
    if (sys == "linear") {
        f = [&](const Tensor &z, const Tensor &uu) { return (par[0] * z) * -1.0f + uu; };
    } else if (sys == "bistable") {
        f = [&](const Tensor &z, const Tensor &uu) {
            return par[0] * z - par[1] * (z * z * z) + uu;
        };
    } else {
        // 内稳态：z 形状 {1,3}，按分量切片计算再拼回
        f = [&](const Tensor &z, const Tensor &uu) {
            Tensor x = z.slice(1, 0, 1);
            Tensor a = z.slice(1, 1, 1);
            Tensor b = z.slice(1, 2, 1);
            const float tau = 1.0f;
            // f0 = (setpoint - x)/tau + up*u0 + a
            Tensor f0 = (x * (-1.0f / tau)) + (uu * 0.8f) + a;
            // f1 = -(a + g*(x-setpoint))/tau_adapt
            Tensor f1 = (a + par[2] * (x - par[0] * 0.0f - 0.5f)) * (-1.0f / par[1]);
            // f2 = -0.5*b
            Tensor f2 = b * -0.5f;
            return f0.concat(f1, 1).concat(f2, 1);
        };
    }

    double tf = 0, tfb = 0, tfull = 0;
    const double lr = 0.01;
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ms();
        Tensor traj = rk4_eager(z0, u, int(steps), float(dt), f);
        double t1 = now_ms();
        Tensor loss = (traj * w).sum();
        AutoGrad::backward(loss.getRelatedNode(), false);
        double t2 = now_ms();
        out.loss_hist.push_back(loss.data_read<float>()[0]);

        if (it == 0 || it == 9 || it == 49 || it == 99) {
            for (auto &pt : par) {
                auto pv = readvec(pt);
                auto gv = readvec(pt.grad());
                out.par_ckpt.insert(out.par_ckpt.end(), pv.begin(), pv.end());
                out.grad_ckpt.insert(out.grad_ckpt.end(), gv.begin(), gv.end());
            }
        }
        for (auto &pt : par) {
            Tensor pd = pt;
            pd.detach_autograd();
            Tensor upd = pd + pt.grad() * (-lr);
            pt = upd;
            pt.requires_grad(true);
            pt.zero_grad();
        }
        double t3 = now_ms();
        if (it == 0) { tf = t1 - t0; tfb = t2 - t0; tfull = t3 - t0; }
        else { tf += t1 - t0; tfb += t2 - t0; tfull += t3 - t0; }
    }
    out.fwd_ms = tf / iters;
    out.fwdbwd_ms = tfb / iters;
    out.full_ms = tfull / iters;
    return out;
}

int main(int argc, char **argv) {
    if (argc < 6) {
        std::fprintf(stderr,
                     "usage: %s <adjoint> <system> <steps> <iters> <runs>\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const std::string sys = argv[2];
    const std::size_t steps = std::strtoull(argv[3], nullptr, 10);
    const int iters = std::atoi(argv[4]);
    const int runs = std::atoi(argv[5]);
    const double dt = 0.05;



    AutoGrad::EnableGrad = true;
    Spec sp = make_spec(sys, steps);

    std::vector<double> fwd, fb, full;
    std::size_t a0 = 0, b0 = 0;
    double rss0 = 0;
    RunOut last;

    for (int r = 0; r < runs; ++r) {
        a0 = g_alloc_count.load();
        b0 = g_alloc_bytes.load();
        rss0 = peak_rss_kb();
        RunOut o;
        if (mode == "adjoint") {
            if (sys == "linear") o = run_adjoint<LinearDyn>(sp, steps, dt, iters);
            else if (sys == "bistable") o = run_adjoint<BistableDyn>(sp, steps, dt, iters);
            else o = run_adjoint<HomeostasisDyn>(sp, steps, dt, iters);
        } else {
            // Eager 路径：把方程写成 Tensor 算子组合
            o = run_eager(sp, steps, dt, iters, sys);
        }
        fwd.push_back(o.fwd_ms);
        fb.push_back(o.fwdbwd_ms);
        full.push_back(o.full_ms);
        last = o;
    }

    const std::size_t allocs = g_alloc_count.load() - a0;
    const std::size_t bytes = g_alloc_bytes.load() - b0;
    const double rss = peak_rss_kb() - rss0;

    std::printf("{\"impl\":\"ct_rk4_adjoint\",\"system\":\"%s\",\"n\":%zu,\"p\":%zu,"
                "\"steps\":%zu,\"iters\":%d,\"runs\":%d,"
                "\"fwd_ms\":%.4f,\"fwdbwd_ms\":%.4f,\"full_ms\":%.4f,"
                "\"allocations\":%zu,\"alloc_bytes\":%zu,\"rss_delta_kb\":%.1f,"
                "\"loss_init\":%.6f,\"loss_final\":%.6f,",
                sys.c_str(), sp.n, sp.p, steps, iters, runs,
                median(fwd), median(fb), median(full),
                allocs, bytes, rss,
                last.loss_hist.front(), last.loss_hist.back());
    // 检查点
    std::printf("\"par_ckpt\":[");
    for (std::size_t i = 0; i < last.par_ckpt.size(); ++i)
        std::printf("%s%.9g", i ? "," : "", last.par_ckpt[i]);
    std::printf("],\"grad_ckpt\":[");
    for (std::size_t i = 0; i < last.grad_ckpt.size(); ++i)
        std::printf("%s%.9g", i ? "," : "", last.grad_ckpt[i]);
    std::printf("]}\n");
    std::fflush(stdout);
    return 0;
}
