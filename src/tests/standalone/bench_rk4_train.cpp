/**
 * @file bench_rk4_train.cpp
 * @brief RM-08a 审计用：CTorch 上的可微分 RK4 训练基准
 *
 * 目的
 * ----
 * 判断 CTorch 能否承担「可微分积分训练」：
 *   前向（RK4 多步）→ 反向 → 参数更新，全链路跑通并计时。
 *
 * 系统
 * ----
 *   dz/dt = -k ⊙ z + b ⊙ u        （对角线性系统，只用逐元素算子）
 *   RK4 定步长积分 N 步，预测 y_hat，与目标做 MSE。
 *
 * 为什么只用逐元素算子
 * --------------------
 * 本次审计首要目标是「链路是否通、数值是否正确」，
 * 避免把 matmul 的 API 差异混进结论。矩阵版本另行测试。
 *
 * 输出
 * ----
 * 一行 JSON：设备、前向/反向/整轮耗时、最终 loss、梯度校验和。
 * 与 bench_rk4_train.py 的输出逐项对比即可验证数值与梯度一致性。
 */

#include "Tensor.h"
#include "AutoGrad.h"
#include "Ctools.h"
#include "Arena.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <algorithm>
#include <thread>
#include <string>

using namespace ct;

namespace {

constexpr int kDim = 8;
constexpr int kSteps = 200;
constexpr float kDt = 0.05f;

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

void syncDevice(DeviceType d) {
#ifdef __APPLE__
    if (d == DeviceType::kMPS) {
        MPS_flush_wait(true);
    }
#else
    (void)d;
#endif
}

Tensor makeVec(const std::vector<float> &v, DeviceType dev) {
    Tensor t(ShapeTag{}, {static_cast<size_t>(v.size())}, DType::kFloat, dev);
    std::copy(v.begin(), v.end(), t.data_write<float>());
    return t;
}

/// RK4 前向：返回最终状态（保留计算图）
Tensor rk4_forward(const Tensor &z0, const Tensor &k, const Tensor &u, DeviceType dev) {
    Tensor z = z0;
    for (int i = 0; i < kSteps; ++i) {
        // f(z) = -k ⊙ z + u
        auto f = [&](const Tensor &zz) { return (k * zz) * -1.0f + u; };
        Tensor k1 = f(z);
        Tensor k2 = f(z + k1 * (kDt * 0.5f));
        Tensor k3 = f(z + k2 * (kDt * 0.5f));
        Tensor k4 = f(z + k3 * kDt);
        z = z + (k1 + k2 * 2.0f + k3 * 2.0f + k4) * (kDt / 6.0f);
    }
    (void)dev;
    return z;
}

double checksum(const Tensor &t) {
    const float *p = t.data_read<float>();
    double s = 0.0;
    for (int i = 0; i < kDim; ++i) s += static_cast<double>(p[i]) * (i + 1);
    return s;
}

/// 分阶段计时：把训练轮里未解释的耗时拆开
///
/// 两条纪律（第一版就栽在这）：
///   1. 被计时的闭包**不能修改被测张量**，否则后续读到的梯度是另一个图的
///   2. 每个阶段先预热一次，否则首次运行会把 C3 编译成本算进稳态耗时
void run_phases(DeviceType dev, const char *name) {
    AutoGrad::EnableGrad = true;
    std::vector<float> z0v(kDim), kv(kDim), uv(kDim), tv(kDim);
    for (int i = 0; i < kDim; ++i) {
        z0v[i] = 0.5f + 0.1f * i; kv[i] = 0.5f + 0.2f * i;
        uv[i] = 1.0f; tv[i] = 0.2f;
    }
    auto makeK = [&] {
        Tensor k = makeVec(kv, dev);
        k.requires_grad(true);
        return k;
    };
    Tensor z0 = makeVec(z0v, dev), u = makeVec(uv, dev), target = makeVec(tv, dev);
    const float lr = 0.01f;

    auto step_fwd = [&](Tensor &k) {
        Tensor z = rk4_forward(z0, k, u, dev);
        return z;
    };
    auto step_fwdbwd = [&](Tensor &k) {
        Tensor z = rk4_forward(z0, k, u, dev);
        Tensor d = z + target * -1.0f;
        Tensor l = (d * d).mean();
        AutoGrad::backward(l.getRelatedNode(), false);
        syncDevice(dev);
    };
    auto step_full = [&](Tensor &k) {
        Tensor z = rk4_forward(z0, k, u, dev);
        Tensor d = z + target * -1.0f;
        Tensor l = (d * d).mean();
        AutoGrad::backward(l.getRelatedNode(), false);
        syncDevice(dev);
        Tensor g = k.grad();
        Tensor nk = k + g * (-lr);   // 新张量，不修改 k
        k.zero_grad();
        syncDevice(dev);
        (void)nk;
    };

    const int reps = 9;
    auto median9 = [&](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto timeit = [&](auto fn) {
        Tensor kk = makeK();
        fn(kk);                       // 预热，不计入
        std::vector<double> ts;
        for (int r = 0; r < reps; ++r) {
            Tensor kx = makeK();
            double t0 = now_ms();
            fn(kx);
            syncDevice(dev);
            ts.push_back(now_ms() - t0);
        }
        return median9(ts);
    };

    double t_fwd = timeit(step_fwd);
    double t_fwdbwd = timeit(step_fwdbwd);
    double t_full = timeit(step_full);

    // 干净的一轮：取梯度逐元素值
    std::string gl;
    {
        Tensor k = makeK();
        Tensor z = rk4_forward(z0, k, u, dev);
        Tensor d = z + target * -1.0f;
        Tensor l = (d * d).mean();
        AutoGrad::backward(l.getRelatedNode(), false);
        syncDevice(dev);
        Tensor g = k.grad();
        const float *gp = g.data_read<float>();
        char buf[40];
        for (int i = 0; i < kDim; ++i) {
            std::snprintf(buf, sizeof(buf), "%s%.9g", i ? "," : "", gp[i]);
            gl += buf;
        }
    }

    std::printf(
        "{\"impl\":\"ctorch\",\"device\":\"%s\",\"fwd_ms\":%.3f,"
        "\"fwd_bwd_ms\":%.3f,\"full_ms\":%.3f,"
        "\"unexplained_ms\":%.3f,\"grad_elements\":[%s]}\n",
        name, t_fwd, t_fwdbwd, t_full, t_full - t_fwdbwd, gl.c_str());
    std::fflush(stdout);
}

/// 直接验证"参数重绑定导致计算图累积"这个假设
///
/// 朴素写法 k = k + g*(-lr) 会让 k 变成带图的新张量，下一轮前向会接着旧图长，
/// 每轮图规模线性增长 → 单轮耗时逐轮上升。
/// 正确写法应当是"脱离图后再更新"（detach + 重建 requires_grad）。
void run_graph_growth(DeviceType dev, const char *name) {
    AutoGrad::EnableGrad = true;
    std::vector<float> z0v(kDim), kv(kDim), uv(kDim), tv(kDim);
    for (int i = 0; i < kDim; ++i) {
        z0v[i] = 0.5f + 0.1f * i; kv[i] = 0.5f + 0.2f * i;
        uv[i] = 1.0f; tv[i] = 0.2f;
    }
    Tensor z0 = makeVec(z0v, dev), u = makeVec(uv, dev), target = makeVec(tv, dev);
    const float lr = 0.01f;
    const int iters = 6;
    // 预热：先把 Scheduler 启动日志与 banner 冲刷出去，
    // 否则它们会插进计时数组中间，导致输出无法解析（已踩过）
    {
        Tensor kw = makeVec(kv, dev);
        kw.requires_grad(true);
        Tensor z = rk4_forward(z0, kw, u, dev);
        Tensor dd = z + target * -1.0f;
        Tensor ll = (dd * dd).mean();
        AutoGrad::backward(ll.getRelatedNode(), false);
        syncDevice(dev);
        kw.zero_grad();
    }
    // banner 由调度线程异步打印，需要留时间让它先落盘
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    std::fflush(stdout);

    auto round = [&](Tensor &k) {
        Tensor z = rk4_forward(z0, k, u, dev);
        Tensor d = z + target * -1.0f;
        Tensor l = (d * d).mean();
        AutoGrad::backward(l.getRelatedNode(), false);
        syncDevice(dev);
        Tensor g = k.grad();
        return g;
    };

    std::string out_naive, out_detach;
    char nb[64];
    // (A) 朴素：直接重绑定
    std::snprintf(nb, sizeof(nb), "{\"impl\":\"ctorch\",\"device\":\"%s\",\"mode\":\"naive_rebind\",\"iters_ms\":[", name);
    out_naive += nb;
    {
        Tensor k = makeVec(kv, dev);
        k.requires_grad(true);
        for (int it = 0; it < iters; ++it) {
            double t0 = now_ms();
            Tensor g = round(k);
            k = k + g * (-lr);          // ← 图上继续长
            k.zero_grad();
            syncDevice(dev);
            std::snprintf(nb, sizeof(nb), "%s%.3f", it ? "," : "", now_ms() - t0);
            out_naive += nb;
        }
    }
    out_naive += "]}";

    // (B) 正确：先 detach 再更新
    std::snprintf(nb, sizeof(nb), "{\"impl\":\"ctorch\",\"device\":\"%s\",\"mode\":\"detach_update\",\"iters_ms\":[", name);
    out_detach += nb;
    {
        Tensor k = makeVec(kv, dev);
        k.requires_grad(true);
        for (int it = 0; it < iters; ++it) {
            double t0 = now_ms();
            Tensor g = round(k);
            Tensor kd = k;              // 拷贝后原地脱图（detach_autograd 是原地操作）
            kd.detach_autograd();
            Tensor nk = kd + g * (-lr);
            nk.requires_grad(true);
            k = nk;
            k.zero_grad();
            syncDevice(dev);
            std::snprintf(nb, sizeof(nb), "%s%.3f", it ? "," : "", now_ms() - t0);
            out_detach += nb;
        }
    }
    out_detach += "]}";
    // 一次性输出，避免与调度线程的 banner 交错（stdout 与 cout 缓冲不同）
    std::fprintf(stdout, "%s\n%s\n", out_naive.c_str(), out_detach.c_str());
    std::fflush(stdout);
}

void run(DeviceType dev, const char *name) {
    AutoGrad::EnableGrad = true;

    std::vector<float> z0v(kDim), kv(kDim), uv(kDim), tv(kDim);
    for (int i = 0; i < kDim; ++i) {
        z0v[i] = 0.5f + 0.1f * i;
        kv[i] = 0.5f + 0.2f * i;          // 待学习参数
        uv[i] = 1.0f;
        tv[i] = 0.2f;
    }
    Tensor k = makeVec(kv, dev);
    k.requires_grad(true);
    Tensor z0 = makeVec(z0v, dev);
    Tensor u = makeVec(uv, dev);
    Tensor target = makeVec(tv, dev);

    // ---- 预热 ----
    for (int w = 0; w < 2; ++w) {
        Tensor z = rk4_forward(z0, k, u, dev);
        Tensor diff = z + target * -1.0f;
        Tensor loss = (diff * diff).mean();
        AutoGrad::backward(loss.getRelatedNode(), false);
        syncDevice(dev);
        k.zero_grad();
    }

    // ---- 前向计时 ----
    const int fwd_reps = 5;
    double fwd_ms = 0.0;
    for (int r = 0; r < fwd_reps; ++r) {
        double t0 = now_ms();
        Tensor z = rk4_forward(z0, k, u, dev);
        syncDevice(dev);
        fwd_ms += now_ms() - t0;
        (void)z;
    }
    fwd_ms /= fwd_reps;

    // ---- 一次完整前向+反向（取最终 loss 与梯度校验和）----
    Tensor z = rk4_forward(z0, k, u, dev);
    Tensor diff = z + target * -1.0f;
    Tensor loss = (diff * diff).mean();
    double t_b0 = now_ms();
    AutoGrad::backward(loss.getRelatedNode(), false);
    syncDevice(dev);
    double bwd_ms = now_ms() - t_b0;

    const float *lv = loss.data_read<float>();
    float final_loss = lv[0];
    Tensor g = k.grad();
    double grad_sum = checksum(g);

    // ---- 完整训练轮计时（前向+反向+更新）----
    const int iters = 5;
    float lr = 0.01f;
    double train_ms = 0.0;
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ms();
        Tensor zz = rk4_forward(z0, k, u, dev);
        Tensor dd = zz + target * -1.0f;
        Tensor l = (dd * dd).mean();
        AutoGrad::backward(l.getRelatedNode(), false);
        syncDevice(dev);
        Tensor gg = k.grad();
        // 手写 SGD：k <- k - lr * g
        k = k + gg * (-lr);
        k.zero_grad();
        syncDevice(dev);
        train_ms += now_ms() - t0;
    }
    train_ms /= iters;

    std::printf(
        "{\"impl\":\"ctorch\",\"device\":\"%s\",\"fwd_ms\":%.3f,\"bwd_ms\":%.3f,"
        "\"train_iter_ms\":%.3f,\"final_loss\":%.8f,\"grad_checksum\":%.6f}\n",
        name, fwd_ms, bwd_ms, train_ms, final_loss, grad_sum);
}

}  // namespace

int main(int argc, char **argv) {
    std::string dev = (argc > 1) ? argv[1] : "cpu";
    bool growth = (argc > 2) && std::string(argv[2]) == "growth";
    if (growth) {
        if (dev == "mps") run_graph_growth(DeviceType::kMPS, "mps");
        else run_graph_growth(DeviceType::kCPU, "cpu");
        return 0;
    }
    bool phases = (argc > 2) && std::string(argv[2]) == "phases";
    if (phases) {
        if (dev == "mps") run_phases(DeviceType::kMPS, "mps");
        else run_phases(DeviceType::kCPU, "cpu");
        return 0;
    }
    if (dev == "mps") {
        run(DeviceType::kMPS, "mps");
    } else {
        run(DeviceType::kCPU, "cpu");
    }
    return 0;
}
