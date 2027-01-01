/**
 * @file rk4_node.cpp
 * @brief RK4 可微积分节点的实现
 *
 * 反向采用伴随法：
 *   λ_s = w_s + (∂F/∂z_{s-1})ᵀ λ_{s+1}
 * 其中 w_s 是下游对该时刻状态的梯度，F 是单步 RK4 映射。
 *
 * 关键点：只需要 VJP（向量 × 雅可比转置），不需要完整 Jacobian。
 * 单步映射的 VJP 由四阶段递推得到，全部可写成 vjp_x / vjp_p 的组合。
 */

#include "ode/rk4_node.h"
#include "Arena.h"
#include "AutoGrad/Nodes/GradAccumulator.h"

#include <cstring>
#include <cstdio>

namespace ct {
namespace ode {

namespace {

// 每次 backward 独占，四个 dk 和 VJP 输出在读取前均完整覆盖。
struct StepWorkspace {
    std::vector<double> dk1, dk2, dk3, dk4, dbuf, dbufp;
    StepWorkspace(std::size_t n, std::size_t p)
        : dk1(n), dk2(n), dk3(n), dk4(n), dbuf(n), dbufp(p) {}
};

/// 单步 RK4 的 VJP（纯反向模式，只用 vjp_x / vjp_p，不构造完整 Jacobian）
///
/// 前向计算图：
///   k1=f(z); z1=z+h/2·k1; k2=f(z1); z2=z+h/2·k2;
///   k3=f(z2); z3=z+h·k3;   k4=f(z3);
///   F = z + h/6(k1 + 2k2 + 2k3 + k4)
///
/// 给定 λ = ∂L/∂F，按逆序累加各中间量的梯度。
/// 这是标准 Neural ODE 伴随做法：只依赖 VJP，可支持任意可微动力学。
void step_vjp(const RK4Node::Meta &mt, std::size_t step,
              const double *zs, const double *lam,
              std::vector<double> &dz, std::vector<double> &dp, StepWorkspace &work) {
    const std::size_t n = mt.n, p = mt.p, m = mt.m;
    const double h = mt.dt;
    const double *uu = &mt.u[step * m];
    const double *z1 = &mt.z1s[step * n];
    const double *z2 = &mt.z2s[step * n];
    const double *z3 = &mt.z3s[step * n];

    auto &[dk1, dk2, dk3, dk4, dbuf, dbufp] = work;
    std::fill(dp.begin(), dp.end(), 0.0);

    // F = z + h/6(k1 + 2k2 + 2k3 + k4)
    for (std::size_t i = 0; i < n; ++i) {
        dz[i] = lam[i];
        dk1[i] = h / 6.0 * lam[i];
        dk2[i] = 2.0 * h / 6.0 * lam[i];
        dk3[i] = 2.0 * h / 6.0 * lam[i];
        dk4[i] = h / 6.0 * lam[i];
    }
    // 以下逐个"计算图节点"反向累加。
    // 纪律：dbuf 是 ∂L/∂(该 f 的输入位置)，只加一次到 dz；
    // 第一版在"vjp 之后"和"状态映射之后"各加了一次，导致梯度约 2 倍。
    auto apply_f = [&](const double *pos, std::vector<double> &dk) {
        mt.vjp_x(pos, mt.par.data(), uu, dk.data(), dbuf.data(), n, p, m);
        mt.vjp_p(pos, mt.par.data(), uu, dk.data(), dbufp.data(), n, p, m);
        for (std::size_t k = 0; k < p; ++k) dp[k] += dbufp[k];
    };

    // k4 = f(z3)；z3 = z + h·k3
    apply_f(z3, dk4);
    for (std::size_t i = 0; i < n; ++i) { dz[i] += dbuf[i]; dk3[i] += h * dbuf[i]; }
    // k3 = f(z2)；z2 = z + h/2·k2
    apply_f(z2, dk3);
    for (std::size_t i = 0; i < n; ++i) { dz[i] += dbuf[i]; dk2[i] += 0.5 * h * dbuf[i]; }
    // k2 = f(z1)；z1 = z + h/2·k1
    apply_f(z1, dk2);
    for (std::size_t i = 0; i < n; ++i) { dz[i] += dbuf[i]; dk1[i] += 0.5 * h * dbuf[i]; }
    // k1 = f(z)
    apply_f(zs, dk1);
    for (std::size_t i = 0; i < n; ++i) dz[i] += dbuf[i];

}

}  // namespace

std::vector<GradPack> RK4Node::backward(const std::vector<Tensor> &downStreamGrads) {
    std::vector<GradPack> ret;
    if (downStreamGrads.empty() || !_meta) return ret;

    const std::size_t n = _meta->n, p = _meta->p, steps = _meta->steps;
    const float *g = downStreamGrads[0].data_read<float>();

    StepWorkspace work(n, p);
    std::vector<double> oz(n), op(p);
    // 伴随递推：从最后一步往前
    std::vector<double> lam(n, 0.0);
    std::vector<double> grad_par(p, 0.0);
    for (std::size_t s = steps + 1; s-- > 0;) {
        for (std::size_t i = 0; i < n; ++i) lam[i] += static_cast<double>(g[s * n + i]);
        if (s == 0) break;
        // 通过第 s-1 步回传
        const double *zs = &_meta->traj[(s - 1) * n];
        step_vjp(*_meta, s - 1, zs, lam.data(), oz, op, work);
        lam.swap(oz);
        for (std::size_t k = 0; k < p; ++k) grad_par[k] += op[k];
    }


    // 打包梯度
    auto make_grad = [](const std::vector<double> &v) {
        Tensor t(ShapeTag{}, {v.size()}, DType::kFloat, DeviceType::kCPU);
        float *dst = t.data_write<float>();
        for (std::size_t i = 0; i < v.size(); ++i) dst[i] = static_cast<float>(v[i]);
        return t;
    };

    for (std::size_t i = 0; i < _inputs.size(); ++i) {
        if (_upStreamNodes.size() <= i || !_upStreamNodes[i]) continue;
        if (i == 0) {
            ret.push_back(GradPack{_upStreamNodes[i], {make_grad(lam)}, 0});
        } else if (i == 1) {
            ret.push_back(GradPack{_upStreamNodes[i], {make_grad(grad_par)}, 1});
        }
        // i==2（u）当前不回传
    }
    return ret;
}

void setupRK4Node(Tensor &result, const Tensor &z0, const Tensor &params,
                  const Tensor &u, std::shared_ptr<RK4Node::Meta> meta) {
    Arena &arena = Arena::getInstance();
    const Tensor *ins[3] = {&z0, &params, &u};
    std::vector<std::shared_ptr<Node>> up;
    up.reserve(3);
    std::vector<Tensor> inputs;
    inputs.reserve(3);
    for (int i = 0; i < 3; ++i) {
        const Tensor *in = ins[i];
        inputs.push_back(*in);
        if (in->requires_grad()) {
            if (in->getRelatedNode() == nullptr) {
                in->setRelatedNode(arena.invoke<GradAccumulator>(in->getWeakPtr()));
            }
            up.push_back(in->getRelatedNode());
        } else {
            up.push_back(nullptr);
        }
    }
    // 关键：结果张量必须有一个**持久的 shared_ptr owner**，
    // 否则注册时传出的 weak_ptr 立即失效（第一版就是这样段错误的）。
    // 与 DataCore::registerNode 的做法保持一致。
    auto result_ptr = std::make_shared<Tensor>(result);
    std::weak_ptr<Tensor> weak = result_ptr;
    const auto node = arena.invoke<RK4Node>(std::move(up), inputs, weak, std::move(meta));
    if (auto locked = weak.lock()) {
        locked->setRelatedNode(node);
        node->setResultOwner(result_ptr);   // 节点持有结果，保证生命周期
        result.setRelatedNode(node);        // 返回出去的那份也指向同一节点
        for (auto &u : node->getUpStreamNodes()) {
            if (u) u->increase();
        }
    }
}

}  // namespace ode
}  // namespace ct
