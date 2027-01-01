// probe_m02 <case>：逐项确认 Tensor 广播/自动微分/mean 行为
#include "Tensor.h"
#include "AutoGrad.h"
#include <cstdio>
#include <cstdlib>
#include <string>
using namespace ct;

static Tensor fill2(size_t r, size_t c, float v) {
    Tensor t(ShapeTag{}, {r, c}, DType::kFloat, DeviceType::kCPU);
    float *p = t.data_write<float>();
    for (size_t i = 0; i < r * c; ++i) p[i] = v + 0.01f * (i % 7);
    return t;
}
static Tensor fill1(size_t n, float v) {
    Tensor t(ShapeTag{}, {n}, DType::kFloat, DeviceType::kCPU);
    float *p = t.data_write<float>();
    for (size_t i = 0; i < n; ++i) p[i] = v;
    return t;
}
int main(int argc, char **argv) {
    std::string c = argc > 1 ? argv[1] : "1";
    const size_t B = 8, D = 6;
    if (c == "1") { // add [B,D] + [D]
        Tensor a = fill2(B, D, 0.2f), b = fill1(D, 0.3f);
        Tensor y = a + b;
        std::printf("case1 ok shape=%zu,%zu v=%f\n", y.shape()[0], y.shape()[1], y.data_read<float>()[0]);
    } else if (c == "2") { // add [B,D] + [B,1] via mean keepdim
        Tensor a = fill2(B, D, 0.2f);
        Tensor m = a.mean(1, true);
        std::printf("mean shape=%zu,%zu\n", m.shape().size() > 1 ? m.shape()[1] : 0, m.shape()[0]);
        Tensor y = a + m * -1.0f;
        std::printf("case2 ok numel=%zu v=%f\n", y.numel(), y.data_read<float>()[0]);
    } else if (c == "3") { // broadcast_to [B,1] -> [B,D]
        Tensor a = fill2(B, D, 0.2f);
        Tensor m = a.mean(1, true);
        Tensor mb = m.broadcast_to({B, D});
        Tensor y = a + mb * -1.0f;
        std::printf("case3 ok numel=%zu v=%f\n", y.numel(), y.data_read<float>()[0]);
    } else if (c == "4") { // broadcast_to [D] -> [B,D]
        Tensor b = fill1(D, 0.3f);
        Tensor bb = b.broadcast_to({B, D});
        Tensor a = fill2(B, D, 0.2f) + bb;
        std::printf("case4 ok numel=%zu v=%f\n", a.numel(), a.data_read<float>()[0]);
    } else if (c == "5") { // matmul [B,D]@[D,D] + b
        Tensor X = fill2(B, D, 0.2f), W = fill2(D, D, 0.1f), b = fill1(D, 0.3f);
        Tensor Y = (X.matmul(W) + b).tanh();
        std::printf("case5 ok shape=%zu,%zu v=%f\n", Y.shape()[0], Y.shape()[1], Y.data_read<float>()[0]);
    } else if (c == "6") { // backward: matmul -> tanh -> add bias -> mean
        AutoGrad::EnableGrad = true;
        Tensor X = fill2(B, D, 0.2f);
        Tensor W = fill2(D, D, 0.1f); W.requires_grad(true);
        Tensor b = fill1(D, 0.3f); b.requires_grad(true);
        Tensor Y = (X.matmul(W) + b).tanh();
        Tensor T = fill2(B, D, 0.4f);
        Tensor d = Y + T * -1.0f;
        Tensor l = (d * d).mean();
        AutoGrad::backward(l.getRelatedNode(), false);
        Tensor g = W.grad();
        std::printf("case6 ok loss=%f gnumel=%zu g0=%f\n", l.data_read<float>()[0], g.numel(), g.numel() ? g.data_read<float>()[0] : 0.f);
    } else if (c == "7") { // div tensor + sqrt
        Tensor a = fill2(B, D, 0.2f), r = fill2(B, D, 0.5f);
        Tensor y = a / r.sqrt();
        std::printf("case7 ok v=%f\n", y.data_read<float>()[0]);
    } else if (c == "8") { // mean dim=1 keepdim false
        Tensor a = fill2(B, D, 0.2f);
        Tensor m = a.mean(1, false);
        std::printf("case8 ok numel=%zu v=%f\n", m.numel(), m.data_read<float>()[0]);
    }
    return 0;
}
