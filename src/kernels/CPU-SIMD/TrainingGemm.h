#pragma once
// Optional reference for *tracked forward* FP32 matrix products on Accelerate.
// Native inference and backward must not switch to a different arithmetic mode
// depending on whether C3 is available. No JIT or Tensor ABI changes.
#include "AutoGrad.h"
#include <algorithm>
#include <vector>
namespace ctorch::kernels::cpu {
inline void trainingGemm(const float* a,const float* b,float* out,
                         size_t m,size_t k,size_t n,bool ta,bool tb,int lda,int ldb) {
    const auto ax=ta?CblasTrans:CblasNoTrans;
    const auto bx=tb?CblasTrans:CblasNoTrans;
    // Bound per-thread retention even after a large batch. Temporary buffers
    // exceeding this budget have call lifetime, and cannot escape via out.
    constexpr size_t retainedBytes=4*1024*1024;
#if CT_FP32_TRAIN_GEMM == 2
    thread_local std::vector<float> cache;
    std::vector<float> spill;
    auto& scratch=m*n<=retainedBytes/sizeof(float)?cache:spill;
    if(scratch.capacity()<m*n)std::vector<float>(m*n).swap(scratch);
    scratch.resize(m*n);
    const auto half=k/2;
    cblas_sgemm(CblasRowMajor,ax,bx,m,n,half,1.f,a,lda,b,ldb,0.f,out,n);
    cblas_sgemm(CblasRowMajor,ax,bx,m,n,k-half,1.f,
                a+(ta?half*lda:half),lda,b+(tb?half:half*ldb),ldb,0.f,scratch.data(),n);
    for(size_t i=0;i<m*n;++i)out[i]+=scratch[i];
#elif CT_FP32_TRAIN_GEMM == 64
    // Preserve physical storage for transpose folding. Inputs and outputs
    // remain binary32. Only the two operands and product are widened here.
    thread_local std::vector<double> cache;
    std::vector<double> spill;
    const size_t count=m*k+k*n+m*n;
    auto& tmp=count<=retainedBytes/sizeof(double)?cache:spill;
    if(tmp.capacity()<count)std::vector<double>(count).swap(tmp);
    tmp.resize(count);
    double* x=tmp.data();double* y=x+m*k;double* z=y+k*n;
    std::copy_n(a,m*k,x);std::copy_n(b,k*n,y);
    cblas_dgemm(CblasRowMajor,ax,bx,m,n,k,1.,x,lda,y,ldb,0.,z,n);
    std::copy_n(z,m*n,out);
#else
#error Unsupported CT_FP32_TRAIN_GEMM
#endif
}
}
