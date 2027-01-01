#pragma once
#include <cstddef>

namespace ctorch::kernels::cpu {
// A nonempty strided FP32 dot, rounded once, even if intermediate
// products would overflow or underflow in binary32.
float exactDotF32(const float* a,size_t stepA,const float* b,size_t stepB,size_t n);
// Backward of mean on a nonempty reduction axis.
float meanGradient(float upstream,size_t length);
double meanGradient(double upstream,size_t length);
// Dense [outer, length, inner] -> [outer, inner]. Nonempty, nonoverlapping
// buffers. Tensor dispatch handles empty inputs and materializes strided views.
void reduce(const float* input, size_t outer, size_t length, size_t inner,
            float* output, bool mean);
void reduce(const double* input, size_t outer, size_t length, size_t inner,
            double* output, bool mean);
}
