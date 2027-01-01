/**
 * @file rk4_mlp.h
 * @brief 专用 MLP 动力学的融合 VJP（供 RK4 伴随使用）
 *
 * 动机
 * ----
 * RM-08a 的非线性候选模型是
 *     dZ/dt = A·Z + MLP_θ(Z, u) + B·u
 * 其中 MLP 是两层 tanh 网络。用通用自动微分跑它当然可以，但每次
 * 都要走框架的算子调度。对 483 个参数、3 维状态这种规模，手推 VJP 更划算。
 *
 * 动力学
 * ------
 *   x = [Z; u]                      (d = n + m)
 *   h = tanh(W1 x + b1)             (H 维)
 *   f = A·Z + W2 h + b2 + B·u       (n 维)
 *
 * 反向（给定伴随 λ = ∂L/∂f）
 * --------------------------
 *   δ         = (W2ᵀ λ) ⊙ (1 − h²)      (H 维)
 *   ∇W2 L     = λ hᵀ                     (n×H)
 *   ∇b2 L     = λ                        (n)
 *   ∇W1 L     = δ xᵀ                     (H×d)
 *   ∇b1 L     = δ                        (H)
 *   ∇x L      = W1ᵀ δ                    (d)  → 前 n 个是 ∇Z
 *   ∇A L      = λ Zᵀ                     (n×n)
 *   ∇B L      = λ uᵀ                     (n×m)
 *
 * **一次反向同时得到对 Z 和对全部参数的梯度**，不需要构造 Jacobian，
 * 也不需要 n_out 次反向。这正是指导意见里指出的路线。
 */

#ifndef CTORCH_RK4_MLP_H
#define CTORCH_RK4_MLP_H

#include "ode/rk4_workspace.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace ct {
namespace ode {

/**
 * @brief 两层 tanh MLP 动力学及其融合 VJP
 *
 * 参数布局（扁平向量，便于当作一个 Tensor 传给优化器）：
 *   [0,            n*H)            W2   （n 行 H 列，行主序）
 *   [n*H,          n*H + n)        b2
 *   [..,           +H*d)           W1   （H 行 d 列，行主序）
 *   [..,           +H)             b1
 *   [..,           +n*n)           A    （n×n，行主序）
 *   [..,           +n*m)           B    （n×m，行主序）
 */
class MLPDynamics {
  public:
    std::size_t n, m, H, d;   ///< 状态维、输入维、隐层宽、d = n+m

    MLPDynamics(std::size_t n_, std::size_t m_, std::size_t H_)
        : n(n_), m(m_), H(H_), d(n_ + m_) {}

    /// 参数总数
    std::size_t param_count() const {
        return n * H + n + H * d + H + n * n + n * m + (use_cubic ? n : 0);
    }

    /// 各段在扁平参数里的偏移
    std::size_t off_W2() const { return 0; }
    std::size_t off_b2() const { return n * H; }
    std::size_t off_W1() const { return off_b2() + n; }
    std::size_t off_b1() const { return off_W1() + H * d; }
    std::size_t off_A() const { return off_b1() + H; }
    std::size_t off_B() const { return off_A() + n * n; }
    /// 三次项系数块（可选，长度 n）。放在 B 之后以保持既有偏移不变。
    std::size_t off_Bc() const { return off_B() + n * m; }
    bool use_cubic = false;   ///< 是否启用 −Bc⊙Z³ 项

  private:
    void pack(const double *z, const double *u, double *x) const {
        std::copy_n(z, n, x);
        if (m) std::copy_n(u, m, x + n);
    }

    void hidden(const double *x, const double *par, double *h) const {
        const double *W1 = par + off_W1();
        const double *b1 = par + off_b1();
        for (std::size_t r = 0; r < H; ++r) {
            double acc = b1[r];
            const double *row = W1 + r * d;
            if (d == 6) {
                for (std::size_t c = 0; c < 6; ++c) acc += row[c] * x[c];
            } else {
                for (std::size_t c = 0; c < d; ++c) acc += row[c] * x[c];
            }
            h[r] = std::tanh(acc);
        }
    }

  public:
    /// 每个 RK4 阶段可传入独立的 H 个 double，保留至对应的 vjp。
    void f(const double *z, const double *par, const double *u,
           double *dz, double *h_out = nullptr) const {
        const double *W2 = par + off_W2();
        const double *b2 = par + off_b2();
        const double *A = par + off_A();
        const double *B = par + off_B();
        detail::RK4Scratch<16> input;
        detail::RK4Scratch<128> activation;
        double *x = input.get(d);
        double *h = activation.get(H);
        pack(z, u, x);
        hidden(x, par, h);

        const double *Bc = par + off_Bc();
        // f = A z + W2 h + b2 + B u − Bc⊙z³
        auto bias = [&](std::size_t i) {
            double acc = b2[i];
            if (use_cubic) acc -= Bc[i] * z[i] * z[i] * z[i];
            return acc;
        };
        // 三个独立输出共享 h 的加载，不改变单个输出的归约顺序。
        double sums[3];
        if (n == 3) {
            for (std::size_t i = 0; i < 3; ++i) sums[i] = bias(i);
            for (std::size_t r = 0; r < H; ++r) {
                sums[0] += W2[r] * h[r];
                sums[1] += W2[H + r] * h[r];
                sums[2] += W2[2 * H + r] * h[r];
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            double acc = n == 3 ? sums[i] : bias(i);
            if (n != 3) {
                for (std::size_t r = 0; r < H; ++r) acc += W2[i * H + r] * h[r];
            }
            for (std::size_t j = 0; j < n; ++j) acc += A[i * n + j] * z[j];
            for (std::size_t j = 0; j < m; ++j) acc += B[i * m + j] * u[j];
            dz[i] = acc;
        }
        if (h_out) std::copy_n(h, H, h_out);
    }

    /**
     * @brief 融合 VJP：给定 λ = ∂L/∂f，同时回传 ∂L/∂z 与 ∂L/∂par
     *
     * 一次调用完成全部梯度，等价于一次反向传播。
     */
    void vjp(const double *z, const double *par, const double *u,
             const double *lam, double *gz, double *gpar) const {
        vjp(z, par, u, lam, gz, gpar, nullptr);
    }

    /// cached_h 必须来自同一阶段、同一组参数的 f，且不与输出重叠。
    /// 空指针走重算路径。gz、gpar 全量覆盖，跨阶段累加由调用方负责。
    void vjp(const double *z, const double *par, const double *u,
             const double *lam, double *gz, double *gpar, const double *cached_h) const {
        const double *W2 = par + off_W2();
        const double *W1 = par + off_W1();
        const double *A = par + off_A();
        detail::RK4Scratch<16> input;
        detail::RK4Scratch<128> activation;
        double *x = input.get(d);
        pack(z, u, x);
        const double *h = cached_h;
        if (!h) {
            double *buf = activation.get(H);
            hidden(x, par, buf);
            h = buf;
        }

        double *gW2 = gpar + off_W2();
        double *gb2 = gpar + off_b2();
        double *gW1 = gpar + off_W1();
        double *gb1 = gpar + off_b1();
        double *gA = gpar + off_A();
        double *gB = gpar + off_B();

        // gb1 最终就是 δ。沿 W2 各行连续访问，保留每个 r 的累加顺序。
        if (n == 3) {
            const double l0 = lam[0], l1 = lam[1], l2 = lam[2];
            for (std::size_t r = 0; r < H; ++r) {
                double v = 0.0;
                v += W2[r] * l0;
                v += W2[H + r] * l1;
                v += W2[2 * H + r] * l2;
                gb1[r] = v * (1.0 - h[r] * h[r]);
            }
        } else {
            std::fill_n(gb1, H, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const double li = lam[i];
                for (std::size_t r = 0; r < H; ++r) gb1[r] += W2[i * H + r] * li;
            }
            for (std::size_t r = 0; r < H; ++r) gb1[r] *= (1.0 - h[r] * h[r]);
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double li = lam[i];
            for (std::size_t r = 0; r < H; ++r) gW2[i * H + r] = li * h[r];
            gb2[i] = li;
        }
        // ∇A = λ zᵀ ; ∇B = λ uᵀ
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) gA[i * n + j] = lam[i] * z[j];
            for (std::size_t j = 0; j < m; ++j) gB[i * m + j] = lam[i] * u[j];
        }
        if (use_cubic) {
            double *gBc = gpar + off_Bc();
            for (std::size_t i = 0; i < n; ++i) gBc[i] = -lam[i] * z[i] * z[i] * z[i];
        }

        // ∇z = Aᵀλ + W1ᵀδ
        //
        // 第一版只算了 W1ᵀδ，漏了线性项 Aᵀλ —— 单步就有 1.6%~6.3% 误差，
        // 且随步数累积。f = A·Z + MLP + B·u 里 A 也是 z 的函数，必须计入。
        for (std::size_t c = 0; c < n; ++c) {
            double acc = 0.0;
            for (std::size_t i = 0; i < n; ++i) acc += A[i * n + c] * lam[i];
            gz[c] = acc;
        }
        // 同一次遍历写 ∇W1 并累加 W1ᵀδ。小状态保持在寄存器中。
        if (n == 3 && d == 6) {
            double g0 = gz[0], g1 = gz[1], g2 = gz[2];
            for (std::size_t r = 0; r < H; ++r) {
                const double v = gb1[r];
                for (std::size_t c = 0; c < 6; ++c) gW1[r * 6 + c] = v * x[c];
                g0 += W1[r * 6] * v;
                g1 += W1[r * 6 + 1] * v;
                g2 += W1[r * 6 + 2] * v;
            }
            gz[0] = g0;
            gz[1] = g1;
            gz[2] = g2;
        } else {
            for (std::size_t r = 0; r < H; ++r) {
                const double v = gb1[r];
                for (std::size_t c = 0; c < d; ++c) gW1[r * d + c] = v * x[c];
                for (std::size_t c = 0; c < n; ++c) gz[c] += W1[r * d + c] * v;
            }
        }
        // 三次项的**状态**梯度：f 含 −Bc⊙z³，故 ∇_z 有 −3·Bc⊙z² 的对角贡献。
        // 此前只写了参数梯度 gBc，漏了 gz 这一项 —— E22 回归测试 T4 抓到的正是它。
        if (use_cubic) {
            const double *Bc = par + off_Bc();
            for (std::size_t c = 0; c < n; ++c)
                gz[c] += lam[c] * (-3.0 * Bc[c] * z[c] * z[c]);
        }
        // 注：u 的梯度是 W1ᵀδ 的后 m 个分量，当前接口不回传（按计划延后）
    }
};

}  // namespace ode
}  // namespace ct

#endif  // CTORCH_RK4_MLP_H
