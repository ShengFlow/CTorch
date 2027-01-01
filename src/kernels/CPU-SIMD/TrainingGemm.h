#pragma once
#include <cstddef>
namespace ctorch::kernels::cpu {
// Only for mapped dense or folded-transpose storage, k>1. The caller owns
// 'out' and has checked the sizes, strides and integer BLAS dimensions.
void trainingGemm(const float* a,const float* b,float* out,
                  size_t m,size_t k,size_t n,bool ta,bool tb,int lda,int ldb);
}
