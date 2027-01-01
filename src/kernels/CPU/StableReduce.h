#pragma once
#include <cstddef>

namespace ctorch::kernels::cpu {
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
