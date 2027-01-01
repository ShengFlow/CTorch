/**
 * @file rk4_node.h
 * @brief 可微分 RK4 积分的 CTorch 原生 AutoGrad 节点
 *
 * 目标接口
 * --------
 *   auto traj = ct::ode::rk4<Dynamics>(z0, params, u, dt, steps);
 *   auto loss = mse(traj, target);
 *   loss.backward();
 *
 * 输出
 * ----
 * 完整轨迹张量，形状 {(steps+1), n}。下游可以对任意时间片求损失，
 * 反向时节点会收到整条轨迹的梯度并按伴随法回传。
 *
 * 可微输入
 * --------
 *   z0     初始状态，形状 {n}
 *   params 动力学参数，形状 {p}
 *   u      每步输入，形状 {steps, m}（当前版本视为常值，不回传梯度）
 *
 * 设计说明（vjp 预留）
 * --------------------
 * 反向只需要「向量 × 雅可比的转置」即 VJP，不需要完整 Jacobian：
 *   λ·(∂F/∂z) 全部可以拆成若干次 vjp_x / vjp_p 调用。
 * 动力学若提供 vjp_x/vjp_p（未来 NN 动力学），可直接走 VJP 路径；
 * 当前版本对提供 jac_x/jac_p 的解析方程，内部把 Jacobian 乘向量实现成 VJP。
 */

#ifndef CTORCH_RK4_NODE_H
#define CTORCH_RK4_NODE_H

#include "AutoGrad.h"
#include "AutoGrad/Node.h"
#include "Tensor.h"
#include "ode/rk4_adjoint.h"
#include "ode/rk4_workspace.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace ct {
namespace ode {

/// RK4 积分节点：前向算轨迹，反向按伴随法回传 z0 / params 梯度
class RK4Node : public Node {
  public:
    /// 存储反向所需的元信息与轨迹
    struct Meta {
        std::size_t n;      ///< 状态维
        std::size_t p;      ///< 参数维
        std::size_t m;      ///< 输入维
        std::size_t steps;  ///< 积分步数
        double dt;          ///< 步长
        std::vector<double> traj;   ///< (steps+1)×n 轨迹
        std::vector<double> u;      ///< steps×m 输入
        /// 每步的 RK4 内部节点 z1/z2/z3（各 steps×n），反向做 VJP 递推要用
        std::vector<double> z1s, z2s, z3s;
        /// 参数固定值（反向 VJP 需要访问，第一版传 nullptr 导致段错误）
        std::vector<double> par;
        /// 由自由度回调填入的伴随结果：∂L/∂z0、∂L/∂params
        std::vector<double> grad_z0;
        std::vector<double> grad_par;
        /// Jacobian/VJP 钩子；由 rk4() 模板注入
        void (*vjp_x)(const double *, const double *, const double *,
                      const double *lam, double *out,
                      std::size_t, std::size_t, std::size_t) = nullptr;
        void (*vjp_p)(const double *, const double *, const double *,
                      const double *lam, double *out,
                      std::size_t, std::size_t, std::size_t) = nullptr;
    };

    RK4Node(std::vector<std::shared_ptr<Node>> up,
            std::vector<Tensor> inputs,
            const std::weak_ptr<Tensor> &result,
            std::shared_ptr<Meta> meta)
        : Node(std::move(up), std::move(inputs), result), _meta(std::move(meta)) {}

    std::vector<GradPack> backward(const std::vector<Tensor> &downStreamGrads) override;

  private:
    std::shared_ptr<Meta> _meta;
};

/// 前置声明：建立节点并接线（实现见 rk4_node.cpp）
/// 注意参数是**原张量的引用**，不是拷贝：
/// GradAccumulator 需要拿到调用方张量的 weak_ptr，传临时拷贝会让弱引用立即失效，
/// 梯度算出来却无处存放（第一版就是这个错误，梯度恒为 0）。
void setupRK4Node(Tensor &result, const Tensor &z0, const Tensor &params,
                  const Tensor &u, std::shared_ptr<RK4Node::Meta> meta);

/**
 * @brief 构造可微分 RK4 轨迹
 *
 * @tparam Dynamics 需提供 f / jac_x / jac_p（静态函数，double 标量）
 * @return 轨迹张量，形状 {(steps+1), n}
 */
template <typename Dynamics>
Tensor rk4(const Tensor &z0, const Tensor &params, const Tensor &u,
           double dt, std::size_t steps) {
    const std::size_t n = z0.numel();
    const std::size_t p = params.numel();
    const std::size_t m = (u.numel() / steps);

    auto meta = std::make_shared<RK4Node::Meta>();
    meta->n = n; meta->p = p; meta->m = m;
    meta->steps = steps; meta->dt = dt;

    // 输入拷贝到宿主侧 double 缓冲
    std::vector<double> z0v(n), parv(p), uv(steps * m);
    {
        const float *src = z0.data_read<float>();
        for (std::size_t i = 0; i < n; ++i) z0v[i] = src[i];
        const float *sp = params.data_read<float>();
        for (std::size_t i = 0; i < p; ++i) parv[i] = sp[i];
        const float *su = u.data_read<float>();
        for (std::size_t i = 0; i < steps * m; ++i) uv[i] = su[i];
    }
    meta->u = uv;
    meta->par = parv;

    // 前向积分（同时记录 RK4 内部节点，供反向 VJP 递推使用）
    meta->traj.assign((steps + 1) * n, 0.0);
    meta->z1s.assign(steps * n, 0.0);
    meta->z2s.assign(steps * n, 0.0);
    meta->z3s.assign(steps * n, 0.0);
    {
        std::vector<double> z(z0v), k1(n), k2(n), k3(n), k4(n), zt(n);
        for (std::size_t i = 0; i < n; ++i) meta->traj[i] = z[i];
        for (std::size_t s = 0; s < steps; ++s) {
            const double *uu = &uv[s * m];
            Dynamics::f(z.data(), parv.data(), uu, k1.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) zt[i] = z[i] + 0.5 * dt * k1[i];
            for (std::size_t i = 0; i < n; ++i) meta->z1s[s * n + i] = zt[i];
            Dynamics::f(zt.data(), parv.data(), uu, k2.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) zt[i] = z[i] + 0.5 * dt * k2[i];
            for (std::size_t i = 0; i < n; ++i) meta->z2s[s * n + i] = zt[i];
            Dynamics::f(zt.data(), parv.data(), uu, k3.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) zt[i] = z[i] + dt * k3[i];
            for (std::size_t i = 0; i < n; ++i) meta->z3s[s * n + i] = zt[i];
            Dynamics::f(zt.data(), parv.data(), uu, k4.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) {
                z[i] = z[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
                meta->traj[(s + 1) * n + i] = z[i];
            }
        }
    }

    // 输出张量 {(steps+1), n}
    Tensor out(ShapeTag{}, {steps + 1, n}, DType::kFloat, z0.device());
    {
        float *dst = out.data_write<float>();
        for (std::size_t i = 0; i < (steps + 1) * n; ++i) dst[i] = static_cast<float>(meta->traj[i]);
    }

    if (AutoGrad::EnableGrad && (z0.requires_grad() || params.requires_grad())) {
        out.requires_grad(true);
        // 注入 VJP 钩子：λ·J 用有限差分无关的解析 Jacobian 乘向量实现
        meta->vjp_x = [](const double *z, const double *par, const double *uu,
                         const double *lam, double *outv,
                         std::size_t nn, std::size_t pp, std::size_t mm) {
            detail::RK4Scratch<64> scratch;
            double *J = scratch.get(nn * nn);
            std::fill_n(J, nn * nn, 0.0);
            Dynamics::jac_x(z, par, uu, J, nn, pp, mm);
            for (std::size_t j = 0; j < nn; ++j) {
                double acc = 0.0;
                for (std::size_t i = 0; i < nn; ++i) acc += lam[i] * J[i * nn + j];
                outv[j] = acc;
            }
        };
        meta->vjp_p = [](const double *z, const double *par, const double *uu,
                         const double *lam, double *outv,
                         std::size_t nn, std::size_t pp, std::size_t mm) {
            detail::RK4Scratch<2048> scratch;
            double *J = scratch.get(pp * nn);
            std::fill_n(J, pp * nn, 0.0);
            Dynamics::jac_p(z, par, uu, J, nn, pp, mm);
            for (std::size_t k = 0; k < pp; ++k) {
                double acc = 0.0;
                for (std::size_t i = 0; i < nn; ++i) acc += lam[i] * J[k * nn + i];
                outv[k] = acc;
            }
        };

        setupRK4Node(out, z0, params, u, meta);
    }
    return out;
}

}  // namespace ode
}  // namespace ct

#endif  // CTORCH_RK4_NODE_H
