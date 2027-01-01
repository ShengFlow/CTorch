#pragma once
#if defined(CT_ENABLE_MLIR) && !defined(CT_DISABLE_C3)
#include "Tensor.h"
#include <optional>

namespace ct::c3::automatic {
// The scheduler and autograd still see exactly the original dense Add operands.
std::optional<Tensor> tryDeferredAdd(const Tensor& a,const Tensor& b,
                                     const std::shared_ptr<PendingStorage>& pending);
void addScaled(const float* x,const float* y,float scale,float* out,size_t count);
void addRows(const float* x,const float* row,float* out,size_t rows,size_t cols);
}
#endif
