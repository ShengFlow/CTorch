/**
 * @file bench_perf02.cpp
 * @brief CT-PERF-02：算子融合与性能上限对比
 *
 * 实现编号
 * --------
 *   F1  CTorch Eager          —— 逐算子 RK4（当前实现）
 *   F2  CTorch 手写融合        —— 单步 RK4 用一个内核算完（绕过逐算子调度）
 *
 * 另有两项由外部对照：
 *   F0  PyTorch CPU           —— bench_perf02.py
 *   F3/F4 C3 多步融合 / 整循环编译 —— 依赖 C3 是否自动融合，本程序用统计接口观测
 *
 * 为什么要有 F2
 * -------------
 * 如果 C3 的自动融合已经接近手写内核，说明编译器能力足够；
 * 如果差距明显，就给出了明确的优化方向。F2 是这个对照的物理下限。
 *
 * 用法
 * ----
 *   ./bench_perf02 <eager|fused> <dim> <batch> <steps>
 * 输出一行 JSON，含分阶段耗时与 C3 编译/缓存统计。
 */

#include "AutoGrad.h"
#include "Arena.h"
#include "Tensor.h"
#include "Ctools.h"
#include "C3/C3BackwardCapture.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace ct;

namespace {

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

void sync(DeviceType d) {
    (void)d;
#ifdef __APPLE__
    if (d == DeviceType::kMPS) MPS_flush_wait(true);
#endif
}

Tensor make2d(size_t rows, size_t cols, DeviceType dev, float base) {
    Tensor t(ShapeTag{}, {rows, cols}, DType::kFloat, dev);
    float *p = t.data_write<float>();
    for (size_t i = 0; i < rows * cols; ++i) p[i] = base + 0.01f * static_cast<float>(i % 7);
    return t;
}

double checksum(const Tensor &t, size_t n) {
    const float *p = t.data_read<float>();
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(p[i]) * (1.0 + (i % 5));
    return s;
}

/// F1：逐算子 RK4。dz/dt = -k⊙z + u，按 (batch,dim) 逐元素。
Tensor rk4_eager(const Tensor &z0, const Tensor &k, const Tensor &u,
                 int steps, float dt) {
    Tensor z = z0;
    for (int i = 0; i < steps; ++i) {
        auto f = [&](const Tensor &zz) { return (k * zz) * -1.0f + u; };
        Tensor k1 = f(z);
        Tensor k2 = f(z + k1 * (dt * 0.5f));
        Tensor k3 = f(z + k2 * (dt * 0.5f));
        Tensor k4 = f(z + k3 * dt);
        z = z + (k1 + k2 * 2.0f + k3 * 2.0f + k4) * (dt / 6.0f);
    }
    return z;
}

/// F2：把一次 RK4 的四次右端求值合到一个内核里。
///
/// 逐算子写法每一步要发 ~20 个算子（每个算子一次调度 + 一次内存往返）；
/// 融合写法一步只发 1 个内核，中间量留在寄存器/栈上。
/// 这里手写标量循环作为**性能参考上限**，不参与自动微分的图构建，
/// 因此只测前向；反向由有限差分或不测。
Tensor rk4_fused_forward(const Tensor &z0, const Tensor &k, const Tensor &u,
                         int steps, float dt, size_t n) {
    Tensor out(ShapeTag{}, {n}, DType::kFloat, DeviceType::kCPU);
    const float *z0p = z0.data_read<float>();
    const float *kp = k.data_read<float>();
    const float *up = u.data_read<float>();
    float *op = out.data_write<float>();
    for (size_t i = 0; i < n; ++i) {
        float z = z0p[i], ki = kp[i], ui = up[i];
        for (int s = 0; s < steps; ++s) {
            // f(z) = -k*z + u
            float k1 = -ki * z + ui;
            float k2 = -ki * (z + 0.5f * dt * k1) + ui;
            float k3 = -ki * (z + 0.5f * dt * k2) + ui;
            float k4 = -ki * (z + dt * k3) + ui;
            z = z + (dt / 6.0f) * (k1 + 2.0f * k2 + 2.0f * k3 + k4);
        }
        op[i] = z;
    }
    return out;
}

void print_c3_stats(const char *tag, const c3::C3BackwardCapture::Stats &a,
                    const c3::C3BackwardCapture::Stats &b) {
    std::printf("\"%s\":{\"capture\":%zu,\"compile\":%zu,\"cache_hit\":%zu,"
                "\"cache_miss\":%zu,\"bwd_attempt\":%zu,\"bwd_c3\":%zu,"
                "\"bwd_fallback\":%zu}",
                tag,
                b.capture_count - a.capture_count,
                b.compile_count - a.compile_count,
                b.cache_hit_count - a.cache_hit_count,
                b.cache_miss_count - a.cache_miss_count,
                b.backward_attempt_count - a.backward_attempt_count,
                b.backward_c3_attempt_count - a.backward_c3_attempt_count,
                b.backward_eager_fallback_count - a.backward_eager_fallback_count);
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s <eager|fused> <dim> <batch> <steps>\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const size_t dim = std::strtoul(argv[2], nullptr, 10);
    const size_t batch = std::strtoul(argv[3], nullptr, 10);
    const int steps = std::atoi(argv[4]);
    const size_t n = dim * batch;
    const float dt = 0.05f;
    const DeviceType dev = DeviceType::kCPU;

    AutoGrad::EnableGrad = true;

    Tensor z0 = make2d(batch, dim, dev, 0.5f);
    Tensor k = make2d(batch, dim, dev, 0.5f);
    k.requires_grad(true);
    Tensor u = make2d(batch, dim, dev, 1.0f);
    Tensor target = make2d(batch, dim, dev, 0.2f);

    // 预热：必须用**完整步数**跑一遍完整前向+反向。
    // 早先用 min(steps,8) 预热，图形状与正式测量不同，首次反向仍触发编译，
    // 于是 fwd_bwd(121ms) 比 full(20ms) 还慢——顺序不合理，是预热不到位。
    double cold_ms = -1.0;
    {
        double t0 = now_ms();
        Tensor w = rk4_eager(z0, k, u, steps, dt);
        Tensor d = w + target * -1.0f;
        Tensor l = (d * d).mean();
        AutoGrad::backward(l.getRelatedNode(), false);
        sync(dev);
        k.zero_grad();
        cold_ms = now_ms() - t0;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(400));

    auto st0 = c3::C3BackwardCapture::getInstance().getStats();

    double t_fwd = 0.0, t_fwdbwd = 0.0, t_full = 0.0;
    const int reps = 5;

    if (mode == "eager") {
        for (int r = 0; r < reps; ++r) {
            double t0 = now_ms();
            Tensor z = rk4_eager(z0, k, u, steps, dt);
            sync(dev);
            t_fwd += now_ms() - t0;
            (void)z;
        }
        for (int r = 0; r < reps; ++r) {
            double t0 = now_ms();
            Tensor z = rk4_eager(z0, k, u, steps, dt);
            Tensor d = z + target * -1.0f;
            Tensor l = (d * d).mean();
            AutoGrad::backward(l.getRelatedNode(), false);
            sync(dev);
            k.zero_grad();
            t_fwdbwd += now_ms() - t0;
        }
        for (int r = 0; r < reps; ++r) {
            double t0 = now_ms();
            Tensor z = rk4_eager(z0, k, u, steps, dt);
            Tensor d = z + target * -1.0f;
            Tensor l = (d * d).mean();
            AutoGrad::backward(l.getRelatedNode(), false);
            sync(dev);
            Tensor g = k.grad();
            Tensor kd = k;
            kd.detach_autograd();
            k = kd + g * (-0.01f);
            k.requires_grad(true);
            k.zero_grad();
            sync(dev);
            t_full += now_ms() - t0;
        }
    } else {
        for (int r = 0; r < reps; ++r) {
            double t0 = now_ms();
            Tensor o = rk4_fused_forward(z0, k, u, steps, dt, n);
            sync(dev);
            t_fwd += now_ms() - t0;
            (void)o;
        }
        // 手写融合不带自动微分，反向与训练轮记为 -1（不可用）
        t_fwdbwd = -1.0;
        t_full = -1.0;
    }

    auto st1 = c3::C3BackwardCapture::getInstance().getStats();

    std::printf("{\"impl\":\"%s\",\"dim\":%zu,\"batch\":%zu,\"steps\":%d,"
                "\"cold_ms\":%.3f,\"fwd_ms\":%.3f,\"fwd_bwd_ms\":%.3f,\"full_ms\":%.3f,",
                mode.c_str(), dim, batch, steps, cold_ms,
                t_fwd / reps, t_fwdbwd < 0 ? -1.0 : t_fwdbwd / reps,
                t_full < 0 ? -1.0 : t_full / reps);
    print_c3_stats("c3", st0, st1);
    std::printf("}\n");
    std::fflush(stdout);
    return 0;
}
