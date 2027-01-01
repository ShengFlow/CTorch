/**
 * @file rk4_adjoint.h
 * @brief 可微分 RK4 积分器（C++20，模板化动力学，手推伴随反向）
 *
 * 定位
 * ----
 * RM-08 / EGANE 这类可微动力系统研究的专用算子。
 * 不依赖 C3 JIT：整个积分循环在一个内核里完成，中间量留在栈/寄存器上，
 * 避免每步几十个算子的调度开销。
 *
 * 为什么手推伴随而不是自动微分
 * ----------------------------
 * 自动微分要保留整条计算图（N 步 × 4 次求值），内存与调度都爆炸；
 * 伴随法只保留状态轨迹，反向按时间倒推，内存 O(N·n)、计算 O(N)。
 *
 * 模板约定
 * --------
 * Dynamics 需提供三个静态函数（标量类型 S、状态维 n、参数维 p）：
 *   f(z, par, u, dz)           dz/dt = f(z, par, u)
 *   jac_x(z, par, u, Jx)       ∂f/∂z  写入 n×n 行主序
 *   jac_p(z, par, u, Jp)       ∂f/∂par 写入 p×n 行主序（每行是一个参数分量对各状态的导数）
 *
 * 这样方程不写死在积分器里，任意动力学都能复用同一份 RK4+伴随实现。
 */

#ifndef CTORCH_RK4_ADJOINT_H
#define CTORCH_RK4_ADJOINT_H

#include <cstddef>
#include <vector>

namespace ct {
namespace ode {

/**
 * @brief 可微分 RK4 积分器
 *
 * @tparam Dynamics 动力学模板（见文件头约定）
 * @tparam S        标量类型（float / double）
 */
template <typename Dynamics, typename S>
class RK4Adjoint {
  public:
    /**
     * @brief 前向积分
     * @param z0     初始状态，长度 n
     * @param par    参数，长度 p
     * @param u      每步输入，长度 steps×m（行主序）
     * @param steps  积分步数
     * @param h      步长
     * @param keep   是否保留轨迹（反向需要）
     * @return 轨迹，长度 (steps+1)×n；keep=false 时只返回最后一步
     */
    static std::vector<S> forward(const S *z0, const S *par, const S *u,
                                  std::size_t steps, S h,
                                  std::size_t n, std::size_t p, std::size_t m,
                                  bool keep, std::vector<S> &traj) {
        traj.resize(keep ? (steps + 1) * n : n);
        std::vector<S> z(z0, z0 + n);
        std::vector<S> tmp(n);
        if (keep) {
            for (std::size_t i = 0; i < n; ++i) traj[i] = z[i];
        }
        std::vector<S> k1(n), k2(n), k3(n), k4(n), zt(n);
        for (std::size_t s = 0; s < steps; ++s) {
            const S *uu = u + s * m;
            // k1
            Dynamics::f(z.data(), par, uu, k1.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) zt[i] = z[i] + S(0.5) * h * k1[i];
            // k2
            Dynamics::f(zt.data(), par, uu, k2.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) zt[i] = z[i] + S(0.5) * h * k2[i];
            // k3
            Dynamics::f(zt.data(), par, uu, k3.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) zt[i] = z[i] + h * k3[i];
            // k4
            Dynamics::f(zt.data(), par, uu, k4.data(), n, p, m);
            // 更新
            for (std::size_t i = 0; i < n; ++i) {
                z[i] = z[i] + (h / S(6)) * (k1[i] + S(2) * k2[i] + S(2) * k3[i] + k4[i]);
            }
            if (keep) {
                for (std::size_t i = 0; i < n; ++i) traj[(s + 1) * n + i] = z[i];
            }
        }
        if (!keep) {
            for (std::size_t i = 0; i < n; ++i) traj[i] = z[i];
        }
        return traj;
    }

    /**
     * @brief 前向 + 伴随反向
     *
     * @param dL_dzT  损失对**末状态**的梯度，长度 n
     * @param grad_par 输出：损失对参数的梯度，长度 p
     * @param grad_z0  输出：损失对初状态的梯度，长度 n
     *
     * 反向递推（单步 F = RK4(z, par)）：
     *   λ_s = λ_{s+1} · ∂F/∂z
     *   dL/dpar += λ_{s+1} · ∂F/∂par
     *
     * ∂F/∂z   = I + h/6 (A1 + 2A2 + 2A3 + A4)
     *   A1 = ∂f/∂z(z)
     *   A2 = ∂f/∂z(z + h/2 k1) · (I + h/2 A1)
     *   A3 = ∂f/∂z(z + h/2 k2) · (I + h/2 A2)
     *   A4 = ∂f/∂z(z + h k3)   · (I + h  A3)
     * ∂F/∂par = h/6 (B1 + 2B2 + 2B3 + B4)，其中 B 满足同样递推但需计入
     *           中间状态对参数的依赖
     */
    static void forward_backward(const S *z0, const S *par, const S *u,
                                 std::size_t steps, S h,
                                 std::size_t n, std::size_t p, std::size_t m,
                                 const S *dL_dzT,
                                 std::vector<S> &traj,
                                 std::vector<S> &grad_par,
                                 std::vector<S> &grad_z0) {
        // ---- 前向，保留轨迹 ----
        forward(z0, par, u, steps, h, n, p, m, true, traj);

        grad_par.assign(p, S(0));
        std::vector<S> lam(n);
        for (std::size_t i = 0; i < n; ++i) lam[i] = dL_dzT[i];

        // 反向所需的临时量
        //
        // 记号（务必与推导一致，第一版就在这里写错）：
        //   Jx[i][j] = ∂f_i/∂z_j          （n×n）
        //   Jp[k][i] = ∂f_i/∂par_k        （p×n，每行是一个参数分量对各状态的导数）
        //   A = ∂F/∂z                      （n×n）
        //   B[k] = ∂F/∂par_k               （p 个长度 n 的行向量）
        //
        // 递推（z1 = z + h/2·k1, z2 = z + h/2·k2, z3 = z + h·k3）：
        //   A1 = Jx(z)                    A2 = Jx(z1)·(I + h/2·A1)
        //   A3 = Jx(z2)·(I + h/2·A2)      A4 = Jx(z3)·(I + h·A3)
        //   B1 = Jp(z)
        //   B2 = Jp(z1)·(I + h/2·A1) + Jx(z1)·(h/2·B1)
        //   B3 = Jp(z2)·(I + h/2·A2) + Jx(z2)·(h/2·B2)
        //   B4 = Jp(z3)·(I + h·A3)   + Jx(z3)·(h·B3)
        std::vector<S> k1(n), k2(n), k3(n);
        std::vector<S> Jx(n * n), Jp(p * n);
        std::vector<S> A1(n * n), A2(n * n), A3(n * n), A4(n * n);
        std::vector<S> B1(p * n), B2(p * n), B3(p * n), B4(p * n);
        std::vector<S> z1(n), z2(n), z3(n), lam_new(n);
        std::vector<S> dFdz(n * n), dFdp(p * n);

        for (std::size_t s = steps; s-- > 0;) {
            const S *zs = &traj[s * n];
            const S *uu = u + s * m;

            // 重算本步 k1..k3（前向未保存，按需重算一次）
            Dynamics::f(zs, par, uu, k1.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) z1[i] = zs[i] + S(0.5) * h * k1[i];
            Dynamics::f(z1.data(), par, uu, k2.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) z2[i] = zs[i] + S(0.5) * h * k2[i];
            Dynamics::f(z2.data(), par, uu, k3.data(), n, p, m);
            for (std::size_t i = 0; i < n; ++i) z3[i] = zs[i] + h * k3[i];

            // ---- A1 / B1 @ z ----
            Dynamics::jac_x(zs, par, uu, Jx.data(), n, p, m);
            Dynamics::jac_p(zs, par, uu, Jp.data(), n, p, m);
            A1 = Jx;
            B1 = Jp;

            // ---- A2 / B2 @ z1 ----
            Dynamics::jac_x(z1.data(), par, uu, Jx.data(), n, p, m);
            Dynamics::jac_p(z1.data(), par, uu, Jp.data(), n, p, m);
            // A2 = Jx + (h/2)·Jx·A1
            mat_mul(Jx.data(), A1.data(), A2.data(), n, n, n, S(0.5) * h, false);
            for (std::size_t i = 0; i < n * n; ++i) A2[i] += Jx[i];
            // B2 = Jp(z1) + (h/2)·Jx(z1)·B1
            // 注意：B 的递推**没有** Jp·A 那一项。A 与 B 的推导起点不同：
            //   ∂k1/∂z   = Jx(z)
            //   ∂k1/∂par = Jp(z)      ← 不含 A
            // 第一版把 A 的递推结构套到 B 上，多加了 (h/2)Jp·A1，导致 3.7% 误差。
            for (std::size_t k = 0; k < p; ++k) {
                const S *jp = &Jp[k * n];
                S *b2 = &B2[k * n];
                for (std::size_t i = 0; i < n; ++i) {
                    S acc = S(0);
                    for (std::size_t j = 0; j < n; ++j) acc += Jx[i * n + j] * B1[k * n + j];
                    b2[i] = jp[i] + S(0.5) * h * acc;
                }
            }

            // ---- A3 / B3 @ z2 ----
            Dynamics::jac_x(z2.data(), par, uu, Jx.data(), n, p, m);
            Dynamics::jac_p(z2.data(), par, uu, Jp.data(), n, p, m);
            mat_mul(Jx.data(), A2.data(), A3.data(), n, n, n, S(0.5) * h, false);
            for (std::size_t i = 0; i < n * n; ++i) A3[i] += Jx[i];
            for (std::size_t k = 0; k < p; ++k) {
                const S *jp = &Jp[k * n];
                S *b3 = &B3[k * n];
                for (std::size_t i = 0; i < n; ++i) {
                    S acc = S(0);
                    for (std::size_t j = 0; j < n; ++j) acc += Jx[i * n + j] * B2[k * n + j];
                    b3[i] = jp[i] + S(0.5) * h * acc;
                }
            }

            // ---- A4 / B4 @ z3 ----
            Dynamics::jac_x(z3.data(), par, uu, Jx.data(), n, p, m);
            Dynamics::jac_p(z3.data(), par, uu, Jp.data(), n, p, m);
            mat_mul(Jx.data(), A3.data(), A4.data(), n, n, n, h, false);
            for (std::size_t i = 0; i < n * n; ++i) A4[i] += Jx[i];
            for (std::size_t k = 0; k < p; ++k) {
                const S *jp = &Jp[k * n];
                S *b4 = &B4[k * n];
                for (std::size_t i = 0; i < n; ++i) {
                    S acc = S(0);
                    for (std::size_t j = 0; j < n; ++j) acc += Jx[i * n + j] * B3[k * n + j];
                    b4[i] = jp[i] + h * acc;
                }
            }

            // ---- 组合 ----
            const S c1 = h / S(6);
            for (std::size_t i = 0; i < n * n; ++i) {
                dFdz[i] = c1 * (A1[i] + S(2) * A2[i] + S(2) * A3[i] + A4[i]);
            }
            for (std::size_t i = 0; i < n; ++i) dFdz[i * n + i] += S(1);
            for (std::size_t i = 0; i < p * n; ++i) {
                dFdp[i] = c1 * (B1[i] + S(2) * B2[i] + S(2) * B3[i] + B4[i]);
            }

            // λ_s = λ_{s+1} · dF/dz ；dL/dpar += λ·dF/dpar
            for (std::size_t j = 0; j < n; ++j) {
                S acc = S(0);
                for (std::size_t i = 0; i < n; ++i) acc += lam[i] * dFdz[i * n + j];
                lam_new[j] = acc;
            }
            for (std::size_t k = 0; k < p; ++k) {
                S acc = S(0);
                for (std::size_t i = 0; i < n; ++i) acc += lam[i] * dFdp[k * n + i];
                grad_par[k] += acc;
            }
            lam.swap(lam_new);
        }
        grad_z0.assign(lam.begin(), lam.end());
    }

  private:
    /// out = alpha * (A·B) + (add_identity ? I : 0)；A 为 (r×k)，B 为 (k×c)
    static void mat_mul(const S *A, const S *B, S *out,
                        std::size_t r, std::size_t k, std::size_t c,
                        S alpha, bool add_identity) {
        for (std::size_t i = 0; i < r; ++i) {
            for (std::size_t j = 0; j < c; ++j) {
                S acc = (add_identity && r == c && i == j) ? S(1) : S(0);
                for (std::size_t t = 0; t < k; ++t) acc += alpha * A[i * k + t] * B[t * c + j];
                out[i * c + j] = acc;
            }
        }
    }
    /// out += alpha * (A·B)；A 为 (r×k)，B 为 (k×c)
    static void mat_mul_accum(const S *A, const S *B, S *out,
                              std::size_t r, std::size_t k, std::size_t c, S alpha) {
        for (std::size_t i = 0; i < r; ++i) {
            for (std::size_t j = 0; j < c; ++j) {
                S acc = S(0);
                for (std::size_t t = 0; t < k; ++t) acc += A[i * k + t] * B[t * c + j];
                out[i * c + j] += alpha * acc;
            }
        }
    }
};

}  // namespace ode
}  // namespace ct

#endif  // CTORCH_RK4_ADJOINT_H
