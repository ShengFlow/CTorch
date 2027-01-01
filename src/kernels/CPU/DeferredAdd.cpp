#include "DeferredAdd.h"

#if defined(CT_ENABLE_MLIR) && !defined(CT_DISABLE_C3)
namespace ct::c3::automatic {
// Compiled without fast math or FMA contraction. Match two separately
// rounded FP32 operations, even with cancellation, signed zero or overflow.
void addScaled(const float* x,const float* y,float scale,float* out,size_t count) {
    for (size_t i=0;i<count;++i) {
        const float scaled=y[i]*scale;
        out[i]=x[i]+scaled;
    }
}
void addRows(const float* x,const float* row,float* out,size_t rows,size_t cols) {
    for (size_t r=0;r<rows;++r)
        for (size_t c=0;c<cols;++c)
            out[r*cols+c]=x[r*cols+c]+row[c];
}
}
#endif
