#pragma once
#include "Tensor.h"
#include <span>

namespace ct::optim {
// Separate rounds the product before subtraction. Fused rounds once.
// Keep this explicit across release flags and scalar/SIMD tails.
enum class SgdArithmetic { Separate, Fused };
struct SgdOptions {
    SgdArithmetic arithmetic=SgdArithmetic::Separate;
    bool clear_grad=false;
};
struct SgdStats {
    double grad_squared=0;  // sum(g*g), before clearing
    double abs_change=0;    // sum(abs(stored_after - stored_before))
};

// In-place CPU float32 step on dense parameter/gradient pairs. Pass an
// empty stats span to omit the two reductions. Metadata, overlaps, finite
// data and update range are checked for the entire batch before any store.
// Parameters may not overlap each other or any gradient. Shared gradients
// are read before clearing. Callers own exclusive mutation for this step.
// No Tensor, data pointer or result is retained across calls.
void sgdStep(std::span<Tensor* const> parameters,float learning_rate,
             SgdOptions options={},std::span<SgdStats> stats={});
}
