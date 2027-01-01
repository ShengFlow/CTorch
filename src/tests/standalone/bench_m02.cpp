#ifndef CT_DISABLE_C3
#include "C3/C3Cleanup.h"
#endif
// bench_m02.cpp — CTorch Mission 02 基线负载 W1–W7（DS 编写）
// 用法: bench_m02 <W> <size> <iters> [warmup=5] [settle_ms=800]
//   W1 逐元素长链（8×(mul+add+tanh)），size = numel
//   W2 MatMul+Bias+Tanh，size = numel（B≤64, D=H=size/B）
//   W3 LayerNorm 表达式，size = numel（B≤64, D=size/B）
//   W4 双层 MLP 前向+反向，size = numel（B≤64, D=H=O=size/B）
//   W5 RK4 线性动力学 Eager 表达（前向），size = numel，steps=20
//   W6 RK4 MLP 动力学 Eager 表达（前向），size = 轨迹数 B，steps=10, n=3,m=3,H=48
//   W7 Mission 01 手写融合 MLP 动力学（前向），size = 轨迹数 B，steps=10
// 输出一行 JSON（含 first/mean/median/min 与 C3 统计差值）。

#include "Tensor.h"
#include "AutoGrad.h"
#include "Ctools.h"
#include "ode/rk4_mlp.h"

#ifndef CT_DISABLE_C3
#include "C3/C3BackwardCapture.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace ct;

namespace {

double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

Tensor make2d(size_t r, size_t c, float base) {
    Tensor t(ShapeTag{}, {r, c}, DType::kFloat, DeviceType::kCPU);
    float *p = t.data_write<float>();
    for (size_t i = 0; i < r * c; ++i) p[i] = base + 0.01f * static_cast<float>(i % 11);
    return t;
}
Tensor make1d(size_t n, float base) {
    Tensor t(ShapeTag{}, {n}, DType::kFloat, DeviceType::kCPU);
    float *p = t.data_write<float>();
    for (size_t i = 0; i < n; ++i) p[i] = base + 0.01f * static_cast<float>(i % 11);
    return t;
}

Tensor w1_forward(const Tensor &x, int depth) {
    Tensor t = x;
    for (int i = 0; i < depth; ++i) {
        t = t * 1.1f;
        t = t + 0.3f;
        t = t.tanh();
    }
    return t;
}

struct W2 {
    size_t B, D, H;
    Tensor X, W, b;
    W2(size_t B_, size_t D_) : B(B_), D(D_), H(D_) {
        X = make2d(B, D, 0.2f);
        W = make2d(D, H, 0.05f);
        b = make1d(H, 0.1f);
    }
    Tensor forward() {
        Tensor Y = X.matmul(W);
        return (Y + b.broadcast_to({B, H})).tanh();
    }
};

struct W3 {
    size_t B, D;
    Tensor X, gamma, beta;
    W3(size_t B_, size_t D_) : B(B_), D(D_) {
        X = make2d(B, D, 0.3f);
        gamma = make1d(D, 1.0f);
        beta = make1d(D, 0.0f);
    }
    Tensor forward() {
        Tensor m = X.mean(1, true);
        Tensor d = X + m.broadcast_to({B, D}) * -1.0f;
        Tensor v = (d * d).mean(1, true);
        Tensor r = (v + 1e-5f).sqrt();
        Tensor y = d / r.broadcast_to({B, D});
        return y * gamma.broadcast_to({B, D}) + beta.broadcast_to({B, D});
    }
};

struct W4 {
    size_t B, D, H, O;
    Tensor X, W1, b1, W2, b2, target;
    W4(size_t B_, size_t D_) : B(B_), D(D_), H(D_), O(D_) {
        X = make2d(B, D, 0.2f);
        W1 = make2d(D, H, 0.05f); b1 = make1d(H, 0.1f);
        W2 = make2d(H, O, 0.05f); b2 = make1d(O, 0.1f);
        target = make2d(B, O, 0.4f);
        W1.requires_grad(true); W2.requires_grad(true);
        b1.requires_grad(true); b2.requires_grad(true);
    }
    double forward_ms=0, backward_ms=0;
    unsigned epoch=0;
    double step() {
        constexpr float lr=0.025f;
        Tensor* params[]={&W1,&b1,&W2,&b2};
        for(auto* p:params) p->zero_grad();
        double start=now_ms();
        Tensor h = (X.matmul(W1) + b1.broadcast_to({B, H})).tanh();
        Tensor y = h.matmul(W2) + b2.broadcast_to({B, O});
        Tensor d = y + target * -1.0f;
        Tensor l = (d * d).mean();
        const float loss=l.data_read<float>()[0];
        double mid=now_ms();
        AutoGrad::backward(l.getRelatedNode(), false);
        double end=now_ms();
        forward_ms=mid-start;
        backward_ms=end-mid;
        const bool audit=std::getenv("M02_W4_AUDIT")!=nullptr;
        if(audit) printf("STEP %u %.9g\n",epoch,loss);
        int id=0;
        for(auto* p:params) {
            auto grad=p->grad().contiguous();
            if(grad.shape()!=p->shape() || !grad.data_read<float>())
                throw std::runtime_error("W4 missing gradient");
            auto* data=p->data_write<float>();
            auto* g=grad.data_read<float>();
            bool changed=false;
            for(size_t i=0;i<p->numel();++i) {
                float old=data[i];
                data[i]-=lr*g[i];
                changed |= data[i]!=old;
                if(audit) printf("PARAM %d %zu %.9g %.9g %.9g\n",id,i,old,g[i],data[i]);
            }
            if(audit && !changed) throw std::runtime_error("W4 parameter unchanged");
            ++id;
        }
        ++epoch;
        return loss;
    }
};

Tensor w5_forward(const Tensor &z0, const Tensor &k, const Tensor &u, int steps, float dt) {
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

struct W6 {
    size_t B, H;
    Tensor Z0, u, Am, W1z, W1u, b1, W2m, b2, Bm;
    W6(size_t batch) : B(std::max<size_t>(1, batch)), H(48) {
        Z0 = make2d(B, 3, 0.1f);
        u = make2d(B, 3, 0.2f);
        Am = make2d(3, 3, 0.05f);
        W1z = make2d(3, H, 0.04f);
        W1u = make2d(3, H, 0.04f);
        b1 = make1d(H, 0.05f);
        W2m = make2d(H, 3, 0.04f);
        b2 = make1d(3, 0.05f);
        Bm = make2d(3, 3, 0.05f);
    }
    Tensor f(const Tensor &Z, const Tensor &uu) {
        Tensor x = Z.matmul(W1z) + uu.matmul(W1u) + b1.broadcast_to({B, H});
        Tensor h = x.tanh();
        return Z.matmul(Am) + h.matmul(W2m) + b2.broadcast_to({B, 3}) + uu.matmul(Bm);
    }
    Tensor forward(int steps, float dt) {
        Tensor Z = Z0;
        for (int s = 0; s < steps; ++s) {
            Tensor k1 = f(Z, u);
            Tensor k2 = f(Z + k1 * (dt * 0.5f), u);
            Tensor k3 = f(Z + k2 * (dt * 0.5f), u);
            Tensor k4 = f(Z + k3 * dt, u);
            Z = Z + (k1 + k2 * 2.0f + k3 * 2.0f + k4) * (dt / 6.0f);
        }
        return Z;
    }
};

struct W7 {
    size_t B, n, m, H;
    std::vector<double> z0, par, u;
    ct::ode::MLPDynamics dyn;
    W7(size_t batch) : B(std::max<size_t>(1, batch)), n(3), m(3), H(48), dyn(3, 3, 48) {
        z0.resize(B * n);
        for (size_t i = 0; i < z0.size(); ++i) z0[i] = 0.1 + 0.01 * (i % 7);
        par.assign(dyn.param_count(), 0.05);
        u.assign(m, 0.2);
    }
    void forward(int steps, double dt) {
        std::vector<double> k1(n), k2(n), k3(n), k4(n), zt(n), z(n);
        for (size_t b = 0; b < B; ++b) {
            for (size_t i = 0; i < n; ++i) z[i] = z0[b * n + i];
            for (int s = 0; s < steps; ++s) {
                dyn.f(z.data(), par.data(), u.data(), k1.data());
                for (size_t i = 0; i < n; ++i) zt[i] = z[i] + 0.5 * dt * k1[i];
                dyn.f(zt.data(), par.data(), u.data(), k2.data());
                for (size_t i = 0; i < n; ++i) zt[i] = z[i] + 0.5 * dt * k2[i];
                dyn.f(zt.data(), par.data(), u.data(), k3.data());
                for (size_t i = 0; i < n; ++i) zt[i] = z[i] + dt * k3[i];
                dyn.f(zt.data(), par.data(), u.data(), k4.data());
                for (size_t i = 0; i < n; ++i)
                    z[i] = z[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
        }
    }
};

struct C3Snap {
    size_t capture = 0, compile = 0, hit = 0, miss = 0, fuse_c = 0, fuse_h = 0, fusion_miss = 0,
           mimo_c = 0, mimo_h = 0, bwd_attempt = 0, bwd_c3 = 0, bwd_fallback = 0;
};

C3Snap snap() {
    C3Snap s;
#ifndef CT_DISABLE_C3
    auto st = c3::C3BackwardCapture::getInstance().getStats();
    s.capture = st.capture_count;
    s.compile = st.compile_count;
    s.hit = st.cache_hit_count;
    s.miss = st.cache_miss_count;
    s.fuse_c = st.fusion_compile_count;
    s.fuse_h = st.fusion_hit_count;
    s.fusion_miss = st.fusion_miss_count;
    s.mimo_c = st.mimo_compile_count;
    s.mimo_h = st.mimo_hit_count;
    s.bwd_attempt = st.backward_attempt_count;
    s.bwd_c3 = st.backward_c3_attempt_count;
    s.bwd_fallback = st.backward_eager_fallback_count;
#endif
    return s;
}

}  // namespace

int main(int argc, char **argv) {
#ifndef CT_DISABLE_C3
    ct::c3::ProcessSession session;
#endif
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <W1..W7> <size> <iters> [warmup=5] [settle_ms=800]\n", argv[0]);
        return 2;
    }
    const std::string W = argv[1];
    const size_t size = std::strtoull(argv[2], nullptr, 10);
    const int iters = std::atoi(argv[3]);
    const int warmup = (argc > 4) ? std::atoi(argv[4]) : 5;
    const int settle_ms = (argc > 5) ? std::atoi(argv[5]) : 800;
    const float dt = 0.05f;
    const int w5_steps = 20;
    const int w6_steps = 10;

    AutoGrad::EnableGrad = (W == "W4");

    Tensor x1; W2 *w2 = nullptr; W3 *w3 = nullptr; W4 *w4 = nullptr;
    Tensor z0, kk, uu;
    W6 *w6 = nullptr; W7 *w7 = nullptr;
    size_t PB = (argc > 7) ? std::strtoull(argv[6], nullptr, 10) : 0;
    size_t PD = (argc > 7) ? std::strtoull(argv[7], nullptr, 10) : 0;
    if (PB == 0 || PD == 0) {
        PB = std::min<size_t>(64, std::max<size_t>(1, size / 16));
        PD = std::max<size_t>(1, size / PB);
    }
    if (W == "W1") x1 = make1d(size, 0.2f);
    else if (W == "W2") w2 = new W2(PB, PD);
    else if (W == "W3") w3 = new W3(PB, PD);
    else if (W == "W4") w4 = new W4(PB, PD);
    else if (W == "W5") {
        z0 = make1d(size, 0.2f); kk = make1d(size, 0.5f); uu = make1d(size, 1.0f);
    } else if (W == "W6") w6 = new W6(size);
    else if (W == "W7") w7 = new W7(size);
    else { std::fprintf(stderr, "unknown workload %s\n", W.c_str()); return 2; }

    auto run_once = [&]() -> double {
        switch (W[1]) {
            case '1': { Tensor o = w1_forward(x1, 8); return (double)o.data_read<float>()[0]; }
            case '2': { Tensor o = w2->forward(); return (double)o.data_read<float>()[0]; }
            case '3': { Tensor o = w3->forward(); return (double)o.data_read<float>()[0]; }
            case '4': { return w4->step(); }
            case '5': { Tensor o = w5_forward(z0, kk, uu, w5_steps, dt); return (double)o.data_read<float>()[0]; }
            case '6': { Tensor o = w6->forward(w6_steps, dt); return (double)o.data_read<float>()[0]; }
            case '7': { w7->forward(w6_steps, 0.05); return 0.0; }
        }
        return 0.0;
    };

    C3Snap s0 = snap();
    double t_first0 = now_ms();
    double cksum = run_once();
    double first_ms = now_ms() - t_first0;

    for (int i = 1; i < warmup; ++i) (void)run_once();
    std::this_thread::sleep_for(std::chrono::milliseconds(settle_ms));
    C3Snap s1 = snap();

    std::vector<double> ts;
    ts.reserve(iters);
    double fwd=0, bwd=0;
    double ck = 0;
    for (int i = 0; i < iters; ++i) {
        double t0 = now_ms();
        ck += run_once();
        ts.push_back(now_ms() - t0);
        if(w4) { fwd+=w4->forward_ms; bwd+=w4->backward_ms; }
    }
    C3Snap s2 = snap();
    (void)cksum; (void)ck; (void)s2;

    std::vector<double> sorted = ts;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0; for (double v : ts) sum += v;
    double mean = sum / iters;
    double med = sorted[iters / 2];
    double mn = sorted.front();
    double mx = sorted.back();
    double p90 = sorted[std::min<size_t>(static_cast<size_t>(iters * 9) / 10, iters - 1)];

    std::printf(
        "{\"workload\":\"%s\",\"size\":%zu,\"iters\":%d,\"warmup\":%d,\"settle_ms\":%d,"
        "\"first_ms\":%.4f,\"mean_ms\":%.4f,\"median_ms\":%.4f,\"min_ms\":%.4f,\"max_ms\":%.4f,\"p90_ms\":%.4f,"
        "\"forward_mean_ms\":%.7f,\"backward_mean_ms\":%.7f,\"checksum\":%.9g,"
        "\"c3\":{\"capture\":%zu,\"compile\":%zu,\"cache_hit\":%zu,\"cache_miss\":%zu,"
        "\"fusion_compile\":%zu,\"fusion_hit\":%zu,\"fusion_miss\":%zu,\"mimo_compile\":%zu,\"mimo_hit\":%zu,"
        "\"bwd_attempt\":%zu,\"bwd_c3\":%zu,\"bwd_fallback\":%zu}}\n",
        W.c_str(), size, iters, warmup, settle_ms,
        first_ms, mean, med, mn, mx, p90, fwd/iters, bwd/iters, ck,
        s1.capture - s0.capture, s1.compile - s0.compile, s1.hit - s0.hit, s1.miss - s0.miss,
        s1.fuse_c - s0.fuse_c, s1.fuse_h - s0.fuse_h, s1.fusion_miss - s0.fusion_miss,
        s1.mimo_c - s0.mimo_c, s1.mimo_h - s0.mimo_h,
        s1.bwd_attempt - s0.bwd_attempt, s1.bwd_c3 - s0.bwd_c3, s1.bwd_fallback - s0.bwd_fallback);
    delete w2; delete w3; delete w4; delete w6; delete w7;
    return 0;
}
