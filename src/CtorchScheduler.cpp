/**
 * @file CtorchScheduler.cpp
 * @brief Ctorch 调度器实现
 * @author GhostFace
 * @date 2026/04/04
 */

#include "./../include/CtorchScheduler.h"
#include "./../include/AutoGrad.h"
#include "./../include/DeviceAllocator.h"

#ifdef __APPLE__
// 前向声明 Metal 设备创建函数，避免在 .cpp 中直接 #import <Metal/Metal.h>
// 该函数返回 id<MTLDevice>，在 C++ 侧以 void* 比较是否非空即可。
extern "C" void* MTLCreateSystemDefaultDevice(void);
#else
#include <cpuid.h>
#endif

thread_local bool g_in_recomputation = false;

bool CtorchScheduler::isDeviceAvailable(DeviceType dev_type) {
    // [Dev] v0.5.2+ (2026-08-09): static cache 让 system call (cpuid / MTLCreateSystemDefaultDevice)
    // 只在第一次调用时执行,后续 O(1) 查表。原版每次 dispatch 都调系统调用 0.5-1us,
    // 53848 dispatch/epoch × 1us = 54ms/epoch 净亏。
    // 设备可用性是 startup-time 不变量 (MPS 设备不会运行时插拔,AMX_TILE CPUID 不会运行时变),
    // 缓存安全。
    static const bool kCPU_Available = true;
    static const bool kCUDA_Available = false;
#ifdef __APPLE__
    static const bool kMPS_Available = MTLCreateSystemDefaultDevice() != nullptr;
    static const bool kAMX_Available = true;  // Apple Silicon: AMX 走 Accelerate 框架
#else
    static const bool kMPS_Available = false;
    static const bool kAMX_Available = []() {
        unsigned int eax, ebx, ecx, edx;
        if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
            return (edx & (1u << 24)) != 0;
        }
        return false;
    }();
#endif
    switch (dev_type) {
        case DeviceType::kCPU:  return kCPU_Available;
        case DeviceType::kCUDA: return kCUDA_Available;
        case DeviceType::kMPS:  return kMPS_Available;
        case DeviceType::kAMX:  return kAMX_Available;
        case DeviceType::kSIMD:
            // SIMD 路径依赖编译器 auto-vectorization，默认在 CPU 上可用。
            return true;
        default:
            return false;
    }
}

CtorchScheduler::CtorchScheduler() {
    printf(ESC_START COLOR_INFO"[INFO]  " ESC_END "[%s %" PRIu64 "] Ctorch Scheduler Started\n", getFormattedTimeMs().c_str(), getTimestampMs());
    
    // Allocator 现在由 AllocatorManager::getAllocator() 延迟初始化，
    // 避免 Storage 构造早于 CtorchScheduler 单例时无法获取 MPS buffer。
    initKernels();
}

void CtorchScheduler::initKernels() {
    auto set_bin = [this](op o, DeviceType d, BinaryKernelFunc f) {
        binary_kernels_[static_cast<size_t>(o)][static_cast<size_t>(d)]
            .store(f, std::memory_order_relaxed);
    };
    auto set_unary = [this](op o, DeviceType d, UnaryKernelFunc f) {
        unary_kernels_[static_cast<size_t>(o)][static_cast<size_t>(d)]
            .store(f, std::memory_order_relaxed);
    };
    auto set_unary_inplace = [this](op o, DeviceType d, UnaryInplaceKernelFunc f) {
        unary_inplace_kernels_[static_cast<size_t>(o)][static_cast<size_t>(d)]
            .store(f, std::memory_order_relaxed);
    };
    auto set_softmax = [this](DeviceType d, Tensor (*f)(const Tensor&, int)) {
        softmax_kernels_[static_cast<size_t>(d)].store(f, std::memory_order_relaxed);
    };

    // CPU kernels (BASIC 作为 fallback)
    set_bin(op::Add, DeviceType::kCPU, Add_BASIC_kernel);
    set_bin(op::Sub, DeviceType::kCPU, Sub_BASIC_kernel);
    set_bin(op::Mul, DeviceType::kCPU, Mul_BASIC_kernel);
    set_bin(op::Div, DeviceType::kCPU, Div_BASIC_kernel);
    set_bin(op::MatMul, DeviceType::kCPU, MatMul_BASIC_kernel);
    set_bin(op::Dot, DeviceType::kCPU, Dot_BASIC_kernel);
    set_bin(op::MSE, DeviceType::kCPU, MSE_BASIC_kernel);
    set_bin(op::CE, DeviceType::kCPU, CrossEntropy_BASIC_kernel);
    set_bin(op::MAE, DeviceType::kCPU, MAE_BASIC_kernel);

    set_unary(op::Neg, DeviceType::kCPU, Neg_BASIC_kernel);
    set_unary(op::ReLU, DeviceType::kCPU, ReLU_BASIC_kernel);
    set_unary(op::Cos, DeviceType::kCPU, Cos_BASIC_kernel);
    set_unary(op::Sin, DeviceType::kCPU, Sin_BASIC_kernel);
    set_unary(op::Tanh, DeviceType::kCPU, Tanh_BASIC_kernel);
    set_unary(op::Sigmoid, DeviceType::kCPU, Sigmoid_BASIC_kernel);
    set_unary(op::GELU, DeviceType::kCPU, GELU_BASIC_kernel);
    set_unary(op::SiLU, DeviceType::kCPU, SiLU_BASIC_kernel);  // PEL25 Stage 3.4
    set_bin(op::SwiGLU, DeviceType::kCPU, SwiGLU_BASIC_kernel);  // PEL25 Stage 3.4 (双输入)
    set_unary(op::LReLU, DeviceType::kCPU, LReLU_BASIC_kernel);
    set_unary(op::Log, DeviceType::kCPU, Log_BASIC_kernel);
    set_unary(op::Exp, DeviceType::kCPU, Exp_BASIC_kernel);
    set_unary(op::Sqrt, DeviceType::kCPU, Sqrt_BASIC_kernel);
    set_unary(op::Abs, DeviceType::kCPU, Abs_BASIC_kernel);

    // CPU in-place unary kernels (BASIC fallback)
    set_unary_inplace(op::Neg, DeviceType::kCPU, Neg_BASIC_inplace);
    set_unary_inplace(op::Cos, DeviceType::kCPU, Cos_BASIC_inplace);
    set_unary_inplace(op::Sin, DeviceType::kCPU, Sin_BASIC_inplace);
    set_unary_inplace(op::ReLU, DeviceType::kCPU, ReLU_BASIC_inplace);
    set_unary_inplace(op::Tanh, DeviceType::kCPU, Tanh_BASIC_inplace);
    set_unary_inplace(op::Sigmoid, DeviceType::kCPU, Sigmoid_BASIC_inplace);
    set_unary_inplace(op::GELU, DeviceType::kCPU, GELU_BASIC_inplace);
    set_unary_inplace(op::SiLU, DeviceType::kCPU, SiLU_BASIC_inplace);  // PEL25 Stage 3.4
    set_unary_inplace(op::LReLU, DeviceType::kCPU, LReLU_BASIC_inplace);
    set_unary_inplace(op::Log, DeviceType::kCPU, Log_BASIC_inplace);
    set_unary_inplace(op::Exp, DeviceType::kCPU, Exp_BASIC_inplace);
    set_unary_inplace(op::Abs, DeviceType::kCPU, Abs_BASIC_inplace);

    set_bin(op::Min, DeviceType::kCPU, Min_BASIC_kernel);
    set_bin(op::Max, DeviceType::kCPU, Max_BASIC_kernel);

    set_softmax(DeviceType::kCPU, Softmax_BASIC_kernel);

    // SIMD kernels (优先于 BASIC)
    set_bin(op::Add, DeviceType::kSIMD, Add_SIMD_kernel);
    set_bin(op::Sub, DeviceType::kSIMD, Sub_SIMD_kernel);
    set_bin(op::Mul, DeviceType::kSIMD, Mul_SIMD_kernel);
    set_bin(op::Div, DeviceType::kSIMD, Div_SIMD_kernel);

    set_unary(op::Neg, DeviceType::kSIMD, Neg_SIMD_kernel);
    set_unary(op::ReLU, DeviceType::kSIMD, ReLU_SIMD_kernel);
    set_unary(op::Tanh, DeviceType::kSIMD, Tanh_SIMD_kernel);
    set_unary(op::Sigmoid, DeviceType::kSIMD, Sigmoid_SIMD_kernel);
    set_unary(op::GELU, DeviceType::kSIMD, GELU_SIMD_kernel);
    set_unary(op::SiLU, DeviceType::kSIMD, SiLU_SIMD_kernel);  // PEL25 Stage 3.4
    set_bin(op::SwiGLU, DeviceType::kSIMD, SwiGLU_SIMD_kernel);  // PEL25 Stage 3.4 (双输入)
    set_unary(op::Log, DeviceType::kSIMD, Log_SIMD_kernel);
    set_unary(op::Exp, DeviceType::kSIMD, Exp_SIMD_kernel);
    set_unary(op::Sqrt, DeviceType::kSIMD, Sqrt_SIMD_kernel);
    set_unary(op::Abs, DeviceType::kSIMD, Abs_SIMD_kernel);

    set_bin(op::Min, DeviceType::kSIMD, Min_SIMD_kernel);
    set_bin(op::Max, DeviceType::kSIMD, Max_SIMD_kernel);
    set_bin(op::MatMul, DeviceType::kSIMD, MatMul_SIMD_kernel);
    set_bin(op::Dot, DeviceType::kSIMD, Dot_SIMD_kernel);
    set_bin(op::MSE, DeviceType::kSIMD, MSE_SIMD_kernel);
    set_bin(op::CE, DeviceType::kSIMD, CrossEntropy_SIMD_kernel);
    set_bin(op::MAE, DeviceType::kSIMD, MAE_SIMD_kernel);

    set_unary(op::Sin, DeviceType::kSIMD, Sin_SIMD_kernel);
    set_unary(op::Cos, DeviceType::kSIMD, Cos_SIMD_kernel);
    set_unary(op::LReLU, DeviceType::kSIMD, LReLU_SIMD_kernel);

    set_softmax(DeviceType::kSIMD, Softmax_SIMD_kernel);

    // AMX kernels（目前只有 MatMul 有 AMX 实现）
    // [Fix] v0.5.2 Linux build: AMX 是 macOS 专属 (Accelerate framework), Linux 跳过
    //   DeviceType::kAMX 在 Linux 上不存在, kernel 也不编, 不 register 即可
#ifdef __APPLE__
    set_bin(op::MatMul, DeviceType::kAMX, MatMul_AMX_kernel);
    set_unary(op::GELU, DeviceType::kAMX, GELU_AMX_kernel);
    set_unary(op::SiLU, DeviceType::kAMX, SiLU_AMX_kernel);  // PEL25 Stage 3.4 (AMX 降级)
#endif

    // MPS kernels
    set_bin(op::Add, DeviceType::kMPS, Add_MPS_kernel);
    set_bin(op::Sub, DeviceType::kMPS, Sub_MPS_kernel);
    set_bin(op::Mul, DeviceType::kMPS, Mul_MPS_kernel);
    set_bin(op::Div, DeviceType::kMPS, Div_MPS_kernel);
    set_bin(op::MatMul, DeviceType::kMPS, MatMul_MPS_kernel);
    set_bin(op::Dot, DeviceType::kMPS, Dot_MPS_kernel);
    set_bin(op::MSE, DeviceType::kMPS, MSE_MPS_kernel);
    set_bin(op::CE, DeviceType::kMPS, CrossEntropy_MPS_kernel);
    set_bin(op::MAE, DeviceType::kMPS, MAE_MPS_kernel);
    set_bin(op::Min, DeviceType::kMPS, Min_MPS_kernel);
    set_bin(op::Max, DeviceType::kMPS, Max_MPS_kernel);

    set_unary(op::Neg, DeviceType::kMPS, Neg_MPS_kernel);
    set_unary(op::ReLU, DeviceType::kMPS, ReLU_MPS_kernel);
    set_unary(op::Cos, DeviceType::kMPS, Cos_MPS_kernel);
    set_unary(op::Sin, DeviceType::kMPS, Sin_MPS_kernel);
    set_unary(op::Tanh, DeviceType::kMPS, Tanh_MPS_kernel);
    set_unary(op::Sigmoid, DeviceType::kMPS, Sigmoid_MPS_kernel);
    set_unary(op::GELU, DeviceType::kMPS, GELU_MPS_kernel);
    set_unary(op::LReLU, DeviceType::kMPS, LReLU_MPS_kernel);
    set_unary(op::Log, DeviceType::kMPS, Log_MPS_kernel);
    set_unary(op::Exp, DeviceType::kMPS, Exp_MPS_kernel);
    set_unary(op::Abs, DeviceType::kMPS, Abs_MPS_kernel);

    // MPS in-place unary kernels (P1-3)
    set_unary_inplace(op::Neg, DeviceType::kMPS, Neg_MPS_inplace);
    set_unary_inplace(op::Cos, DeviceType::kMPS, Cos_MPS_inplace);
    set_unary_inplace(op::Sin, DeviceType::kMPS, Sin_MPS_inplace);
    set_unary_inplace(op::ReLU, DeviceType::kMPS, ReLU_MPS_inplace);
    set_unary_inplace(op::Tanh, DeviceType::kMPS, Tanh_MPS_inplace);
    set_unary_inplace(op::Sigmoid, DeviceType::kMPS, Sigmoid_MPS_inplace);
    set_unary_inplace(op::GELU, DeviceType::kMPS, GELU_MPS_inplace);
    set_unary_inplace(op::LReLU, DeviceType::kMPS, LReLU_MPS_inplace);
    set_unary_inplace(op::Log, DeviceType::kMPS, Log_MPS_inplace);
    set_unary_inplace(op::Exp, DeviceType::kMPS, Exp_MPS_inplace);
    set_unary_inplace(op::Abs, DeviceType::kMPS, Abs_MPS_inplace);

    set_softmax(DeviceType::kMPS, Softmax_MPS_kernel);

    // ========== 线性代数专用 kernel 注册（2026-08-10）==========
    // Rot (Givens 旋转) — 用于 JacobiSVD 的列对正交化
    // ApplyHk (Householder 反射应用) — 用于 HouseholderQR 的反射器 apply
    // 优先 AMX 路径（Apple Accelerate cblas_srot / cblas_sgemv + cblas_sger）
    // 其它设备暂未实现（cblas_srot/cblas_sger 在非 Apple 平台也能用 cblas 接口，
    // 后续如果上 CUDA/CPU-x86 可在对应 backend 加 SIMD/BASIC 回退）
#ifdef __APPLE__
    register_rot_kernel(DeviceType::kAMX, Rot_AMX_kernel);
#endif
#ifdef __APPLE__
    register_rot_kernel(DeviceType::kMPS, Rot_AMX_kernel);  // MPS 内存是 shared，AMX kernel 可用 (但 MPS 也 macOS only)
    register_rot_kernel(DeviceType::kCPU, Rot_AMX_kernel);  // CPU 也走 AMX（Accelerate 框架）
    register_rot_kernel(DeviceType::kSIMD, Rot_AMX_kernel);
#endif

#ifdef __APPLE__
    register_applyhk_kernel(DeviceType::kAMX, ApplyHk_AMX_kernel);
#endif
#ifdef __APPLE__
    register_applyhk_kernel(DeviceType::kMPS, ApplyHk_AMX_kernel);
    register_applyhk_kernel(DeviceType::kCPU, ApplyHk_AMX_kernel);
    register_applyhk_kernel(DeviceType::kSIMD, ApplyHk_AMX_kernel);
#endif
}

// ============================================================
// 线性代数专用 dispatch（不走 op enum，2026-08-10）
// ============================================================

void CtorchScheduler::dispatch_rot(Tensor& x, Tensor& y, float c, float s) {
    // 按 device 选 kernel：MPS > AMX > SIMD > CPU > CPU_BASIC
    DeviceType dev = x.device();
    RotKernelFunc f = get_rot_kernel(dev);
    if (f == nullptr) {
        // 回退：MPS → AMX → SIMD → CPU
        if (isDeviceAvailable(DeviceType::kAMX)) {
            f = get_rot_kernel(DeviceType::kAMX);
        }
        if (f == nullptr) {
            f = get_rot_kernel(DeviceType::kSIMD);
        }
        if (f == nullptr) {
            f = get_rot_kernel(DeviceType::kCPU);
        }
    }
    if (f == nullptr) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DEVICE_COMPAT,
                                     "dispatch_rot: 没有可用的 Rot kernel");
    }
    f(x, y, c, s);
}

void CtorchScheduler::dispatch_applyhk(Tensor& M, const Tensor& v, float tau,
                                        std::size_t k_offset, std::size_t p_cols) {
    DeviceType dev = M.device();
    ApplyHkKernelFunc f = get_applyhk_kernel(dev);
    if (f == nullptr) {
        if (isDeviceAvailable(DeviceType::kAMX)) {
            f = get_applyhk_kernel(DeviceType::kAMX);
        }
        if (f == nullptr) {
            f = get_applyhk_kernel(DeviceType::kSIMD);
        }
        if (f == nullptr) {
            f = get_applyhk_kernel(DeviceType::kCPU);
        }
    }
    if (f == nullptr) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DEVICE_COMPAT,
                                     "dispatch_applyhk: 没有可用的 ApplyHk kernel");
    }
    f(M, v, tau, k_offset, p_cols);
}

BinaryKernelFunc CtorchScheduler::selectBestBinary(
    op op_type, DeviceType dev,
    const std::array<std::array<std::atomic<BinaryKernelFunc>, DEVICE_COUNT>, OP_COUNT>& table)
{
    size_t op_idx = static_cast<size_t>(op_type);

    // MPS 张量必须走 MPS kernel
    if (dev == DeviceType::kMPS) {
        BinaryKernelFunc func = table[op_idx][static_cast<size_t>(DeviceType::kMPS)]
            .load(std::memory_order_acquire);
        if (func != nullptr && isDeviceAvailable(DeviceType::kMPS)) {
            return func;
        }
        // [Fix 2026-08-13] MPS kernel 不可用时 fallback 到 CPU
        CtorchError::log(ErrorLevel::WARN, ErrorPlatform::kGENERAL, 
                         ErrorType::PLATFORM_API,
                         "selectBestBinary: no MPS kernel for op=" + std::to_string(static_cast<int>(op_type)) 
                         + ", fallback to CPU");
        return table[op_idx][static_cast<size_t>(DeviceType::kCPU)].load(std::memory_order_acquire);
    }

    // CPU/AMX/SIMD 张量：优先 AMX -> 直接到BASIC（AMX张量不能用SIMD kernel）
    // [Fix 2026-08-13] AMX 仅支持部分 op（如 MatMul），其他 op 需 fallback 到 CPU BASIC
    // 注意：AMX 张量不能调用 CPU-SIMD kernel（SIMD kernel 会拒绝非CPU设备），所以必须直接到BASIC
    if (isDeviceAvailable(DeviceType::kAMX) && dev == DeviceType::kAMX) {
        BinaryKernelFunc func = table[op_idx][static_cast<size_t>(DeviceType::kAMX)]
            .load(std::memory_order_acquire);
        if (func != nullptr) return func;
        // AMX kernel 不可用，优先 fallback 到 CPU SIMD（SIMD 支持 N-D 广播且速度更快）
        BinaryKernelFunc func_simd = table[op_idx][static_cast<size_t>(DeviceType::kSIMD)]
            .load(std::memory_order_acquire);
        if (func_simd != nullptr) return func_simd;
        // 否则 fallback 到 CPU BASIC
        return table[op_idx][static_cast<size_t>(DeviceType::kCPU)].load(std::memory_order_acquire);
    }

    BinaryKernelFunc func = table[op_idx][static_cast<size_t>(DeviceType::kSIMD)]
        .load(std::memory_order_acquire);
    if (func != nullptr) return func;

    func = table[op_idx][static_cast<size_t>(DeviceType::kCPU)].load(std::memory_order_acquire);
    return func;
}

UnaryKernelFunc CtorchScheduler::selectBestUnary(
    op op_type, DeviceType dev,
    const std::array<std::array<std::atomic<UnaryKernelFunc>, DEVICE_COUNT>, OP_COUNT>& table)
{
    size_t op_idx = static_cast<size_t>(op_type);

    // MPS 张量必须走 MPS kernel
    if (dev == DeviceType::kMPS) {
        UnaryKernelFunc func = table[op_idx][static_cast<size_t>(DeviceType::kMPS)]
            .load(std::memory_order_acquire);
        if (func != nullptr && isDeviceAvailable(DeviceType::kMPS)) {
            return func;
        }
        // [Fix 2026-08-13] MPS kernel 不可用时 fallback 到 CPU
        CtorchError::log(ErrorLevel::WARN, ErrorPlatform::kGENERAL, 
                         ErrorType::PLATFORM_API,
                         "selectBestUnary: no MPS kernel for op=" + std::to_string(static_cast<int>(op_type)) 
                         + ", fallback to CPU");
        return table[op_idx][static_cast<size_t>(DeviceType::kCPU)].load(std::memory_order_acquire);
    }

    // CPU/AMX/SIMD 张量：优先 AMX -> 直接到BASIC（AMX张量不能用SIMD kernel）
    // [Fix 2026-08-13] AMX 仅支持部分 op（如 GELU），其他 op 需 fallback 到 CPU BASIC
    // 注意：AMX 张量不能调用 CPU-SIMD kernel（SIMD kernel 会拒绝非CPU设备），所以必须直接到BASIC
    if (isDeviceAvailable(DeviceType::kAMX) && dev == DeviceType::kAMX) {
        UnaryKernelFunc func = table[op_idx][static_cast<size_t>(DeviceType::kAMX)]
            .load(std::memory_order_acquire);
        if (func != nullptr) return func;
        // AMX kernel 不可用，优先 fallback 到 CPU SIMD（速度更快）
        UnaryKernelFunc func_simd = table[op_idx][static_cast<size_t>(DeviceType::kSIMD)]
            .load(std::memory_order_acquire);
        if (func_simd != nullptr) return func_simd;
        // 否则 fallback 到 CPU BASIC
        return table[op_idx][static_cast<size_t>(DeviceType::kCPU)].load(std::memory_order_acquire);
    }

    UnaryKernelFunc func = table[op_idx][static_cast<size_t>(DeviceType::kSIMD)]
        .load(std::memory_order_acquire);
    if (func != nullptr) return func;

    func = table[op_idx][static_cast<size_t>(DeviceType::kCPU)].load(std::memory_order_acquire);
    return func;
}

UnaryInplaceKernelFunc CtorchScheduler::selectBestUnaryInplace(
    op op_type, DeviceType dev,
    const std::array<std::array<std::atomic<UnaryInplaceKernelFunc>, DEVICE_COUNT>, OP_COUNT>& table)
{
    size_t op_idx = static_cast<size_t>(op_type);

    // MPS 张量必须走 MPS kernel
    if (dev == DeviceType::kMPS) {
        UnaryInplaceKernelFunc func = table[op_idx][static_cast<size_t>(DeviceType::kMPS)]
            .load(std::memory_order_acquire);
        if (func != nullptr && isDeviceAvailable(DeviceType::kMPS)) {
            return func;
        }
        return nullptr;
    }

    // CPU/AMX/SIMD 张量：优先 AMX -> SIMD -> BASIC；当前仅 BASIC 实现 in-place，
    // 因此实际会回退到 CPU BASIC。未来可按算子补充 AMX/SIMD in-place 实现。
    if (isDeviceAvailable(DeviceType::kAMX)) {
        UnaryInplaceKernelFunc func = table[op_idx][static_cast<size_t>(DeviceType::kAMX)]
            .load(std::memory_order_acquire);
        if (func != nullptr) return func;
    }

    UnaryInplaceKernelFunc func = table[op_idx][static_cast<size_t>(DeviceType::kSIMD)]
        .load(std::memory_order_acquire);
    if (func != nullptr) return func;

    func = table[op_idx][static_cast<size_t>(DeviceType::kCPU)].load(std::memory_order_acquire);
    return func;
}

Tensor CtorchScheduler::dispatch(const Tensor& a, const Tensor& b, op op_type) {
    if (a.dtype() != b.dtype()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL,ErrorType::DATATYPE,"Ctorch_Scheduler: Tensor类型不一致");
    }
    if (op_type != op::Add && op_type != op::Mul && op_type != op::Sub && op_type != op::Div && op_type != op::CE && op_type != op::MatMul && a.sizes() != b.sizes()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL,ErrorType::DIMENSION,"Ctorch_Scheduler: Tensor形状不一致");
    }

    DeviceType target_dev = getTargetDevice(a, b);
    BinaryKernelFunc target_kernel = selectBestBinary(op_type, target_dev, binary_kernels_);

    if (target_kernel == nullptr) {
        CtorchError::throwException(ErrorPlatform::kGENERAL,ErrorType::PLATFORM_API,"Ctorch_Scheduler: 没有可用的Kernel");
    }
    if (target_dev==DeviceType::kCPU && op_type!=op::MatMul) {
        // The caller's AutoGrad wrapper still records the original view.
        // Conversion here is only an internal, short-lived kernel binding.
        if (!a.is_contiguous()) {
            auto left=a.contiguousRaw();
            if (&a==&b) return target_kernel(left,left);
            if (!b.is_contiguous()) return target_kernel(left,b.contiguousRaw());
            return target_kernel(left,b);
        }
        if (!b.is_contiguous()) return target_kernel(a,b.contiguousRaw());
    }
    return target_kernel(a, b);
}

Tensor CtorchScheduler::dispatch(const Tensor& a, op op_type) {
    DeviceType target_dev = a.device();
    UnaryKernelFunc target_kernel = selectBestUnary(op_type, target_dev, unary_kernels_);

    if (target_kernel == nullptr) {
        CtorchError::throwException(ErrorPlatform::kGENERAL,ErrorType::PLATFORM_API,"Ctorch_Scheduler: 没有可用的Kernel");
    }
    if (target_dev==DeviceType::kCPU && !a.is_contiguous())
        return target_kernel(a.contiguousRaw());
    return target_kernel(a);
}

void CtorchScheduler::dispatch_inplace(Tensor& a, op op_type) {
    if (!supports_unary_memory_overlap(a.device(), op_type)) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::PLATFORM_API,
            "Ctorch_Scheduler: 该算子/设备不支持 in-place");
    }

    DeviceType target_dev = a.device();
    UnaryInplaceKernelFunc target_kernel = selectBestUnaryInplace(op_type, target_dev, unary_inplace_kernels_);

    if (target_kernel == nullptr) {
        CtorchError::throwException(ErrorPlatform::kGENERAL,ErrorType::PLATFORM_API,"Ctorch_Scheduler: 没有可用的 in-place Kernel");
    }
    target_kernel(a);
}

Tensor CtorchScheduler::dispatch_softmax(const Tensor& a, int dim) {
    DeviceType target_dev = a.device();

    if (target_dev == DeviceType::kMPS) {
        auto mps_kernel = softmax_kernels_[static_cast<size_t>(DeviceType::kMPS)]
            .load(std::memory_order_acquire);
        if (mps_kernel != nullptr && isDeviceAvailable(DeviceType::kMPS)) {
            return mps_kernel(a, dim);
        }
        CtorchError::throwException(ErrorPlatform::kGENERAL,ErrorType::PLATFORM_API,"Ctorch_Scheduler: 没有可用的MPS Softmax Kernel");
    }

    // CPU 路径：AMX -> SIMD -> BASIC
    if (isDeviceAvailable(DeviceType::kAMX)) {
        auto amx_kernel = softmax_kernels_[static_cast<size_t>(DeviceType::kAMX)]
            .load(std::memory_order_acquire);
        if (amx_kernel != nullptr) {
            return amx_kernel(a, dim);
        }
    }

    auto simd_kernel = softmax_kernels_[static_cast<size_t>(DeviceType::kSIMD)]
        .load(std::memory_order_acquire);
    if (simd_kernel != nullptr) {
        return simd_kernel(a, dim);
    }

    auto cpu_kernel = softmax_kernels_[static_cast<size_t>(DeviceType::kCPU)]
        .load(std::memory_order_acquire);
    if (cpu_kernel != nullptr) {
        return cpu_kernel(a, dim);
    }

    CtorchError::throwException(ErrorPlatform::kGENERAL,ErrorType::PLATFORM_API,"Ctorch_Scheduler: 没有可用的Softmax Kernel");
    return Tensor();
}

// ============================================================================
// Region Fusion 预走接口 tryRegionDispatch()
// ============================================================================

#ifndef CT_DISABLE_C3
// ---------------------------------------------------------------------------
// C3_PREWALK=0 prevents registration-driven speculation. A history of
// operator names alone cannot prove an unmodified dependency.
static bool prewalkStartEnabled() {
    static const bool v = ([] {
        const char* e = std::getenv("C3_PREWALK");
        return !(e && std::string(e) == "0");
    })();
    return v;
}
namespace {
// A continuation belongs to the exact intermediate value, never to the
// scheduler or the last sequence seen by a thread. Only external operands
// are copied and every fork shares the old immutable snapshots.
struct RegisteredPlan {
    std::vector<Tensor> inputs;
    std::weak_ptr<ct::c3::CompiledKernel> kernel;
    uint64_t generation;
    op activation;
    size_t rows,cols;
    ctorch::TensorAxis bias;

    Tensor eager() const {
        struct Replay {
            bool saved=g_in_recomputation;
            Replay(){ g_in_recomputation=true; }
            ~Replay(){ g_in_recomputation=saved; }
        } guard;
        auto& s=CtorchScheduler::getInstance();
        auto mm=s.dispatch<op::MatMul>(inputs[0],inputs[1]);
        if(inputs.size()==2)return mm;
        return s.dispatch<op::Add>(mm,inputs[2]);
    }
};
struct RegisteredValue final : ct::c3::PendingStorage {
    std::mutex mutex;
    std::shared_ptr<const RegisteredPlan> plan;
    std::optional<Tensor> result;
    explicit RegisteredValue(std::shared_ptr<const RegisteredPlan> p):plan(std::move(p)){}
    char* resolve() override {
        std::lock_guard lock(mutex);
        if(plan) {
            result.emplace(plan->eager());
            plan.reset(); // every read, write or view access ends fusion
        }
        return reinterpret_cast<char*>(result->data_write<float>());
    }
    std::shared_ptr<const RegisteredPlan> prefix() {
        std::lock_guard lock(mutex);
        return plan;
    }
};
Tensor delayRegistered(std::shared_ptr<const RegisteredPlan> plan) {
    Tensor t(PlaceholderTag{},{plan->rows,plan->cols},DType::kFloat,DeviceType::kCPU);
    auto holder=std::make_shared<RegisteredValue>(std::move(plan));
    t.storage()=Storage(std::shared_ptr<char>(&ct::c3::pendingMarker,
                         ct::c3::PendingOwner{std::move(holder)}),t.numel(),DType::kFloat);
    return t;
}
bool regionOperand(const Tensor& t) {
    return !t.requires_grad() && t.device()==DeviceType::kCPU && t.dtype()==DType::kFloat &&
           !t.isLazyBox() && t.is_contiguous() && !t.storage_offset() &&
           !t.storage().empty() && t.numel()==t.storage().size();
}
}
std::optional<Tensor> CtorchScheduler::tryRegionDispatch(
    op op_type, const Tensor& a, const Tensor* b, DeviceType dev) {
#ifdef CT_PROFILE_PERF
    auto _t0 = std::chrono::steady_clock::now();
    struct PerfGuard {
        std::chrono::steady_clock::time_point t0;
        PerfGuard(std::chrono::steady_clock::time_point t) : t0(t) {}
        ~PerfGuard() {
            auto t1 = std::chrono::steady_clock::now();
            ct::c3::C3KernelRegistry::getInstance().recordPerfRegionDispatch(
                (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        }
    } _guard(_t0);
#endif
    // [RD-SEG 2026-08-27] env C3_RD_SEG=1：量化 tryRegionDispatch 各段耗时，定位 forward ~10µs 大头
    struct RdSeg {
        enum { EARLY=0, PREWALK_START=1, PREWALK_MID=2, PREWALK_END=3, TAIL=4, NUM=5 };
        static std::atomic<uint64_t>& N(int i){ static std::atomic<uint64_t> v[NUM]; return v[i]; }
        static std::atomic<uint64_t>& C(int i){ static std::atomic<uint64_t> v[NUM]; return v[i]; }
        static bool on(){ static bool e=[](){auto*p=std::getenv("C3_RD_SEG");return p&&*p=='1';}(); return e; }
    };
    int _rdseg = RdSeg::TAIL;  // 默认末尾 op 匹配路径
    struct RdSegGuard {
        bool on_; std::chrono::steady_clock::time_point t0; int* s;
        RdSegGuard(int* p): on_(RdSeg::on()), t0(), s(p) { if(on_) t0 = std::chrono::steady_clock::now(); }
        ~RdSegGuard(){
            if(!on_ || *s<0 || *s>=RdSeg::NUM) return;
            auto ns=(uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t0).count();
            RdSeg::N(*s).fetch_add(ns,std::memory_order_relaxed); RdSeg::C(*s).fetch_add(1,std::memory_order_relaxed);
            static thread_local uint64_t acc=0;
            if((++acc)%20000==0){
                const char* nm[5]={"early","start","mid","end","tail"};
                fprintf(stderr,"[RD-SEG]");
                for(int i=0;i<5;++i){
                    uint64_t n=RdSeg::N(i).load(), c=RdSeg::C(i).load();
                    fprintf(stderr," %s=%.1fms/%llu(%.2fµs)", nm[i], n*1e-6,
                        (unsigned long long)c, c? (double)n*1e-3/(double)c : 0.0);
                }
                fprintf(stderr,"\n");
            }
        }
    } _rdseg_guard(&_rdseg);

    _rdseg=RdSeg::EARLY;
    if(!prewalkStartEnabled() || dev!=DeviceType::kCPU || ct::detail::g_in_backward() ||
       !regionOperand(a) || (b && !regionOperand(*b)))return {};
    auto& registry=ct::c3::RegionFusionRegistry::getInstance();
    const auto epoch=registry.generation();
    if(op_type==op::MatMul) {
        if(!b || !registry.mayMatchAsFirstOp(op_type) || a.sizes().size()!=2 ||
           b->sizes().size()!=2 || a.sizes()[1]!=b->sizes()[0])return {};
        std::array<ctorch::ShapeView,2> shapes{a.shape_view(),b->shape_view()};
        auto r=registry.findRegionByFirstOp(op_type,shapes);
        if(!r || !r->kernel || !r->active || !r->cost.worthwhile)return {};
        const auto& ops=r->op_seq;
        if((ops.size()!=2 && ops.size()!=3) || ops.front()!=op::MatMul ||
           (ops.size()==3 && ops[1]!=op::Add) ||
           (ops.back()!=op::ReLU && ops.back()!=op::Sigmoid && ops.back()!=op::SiLU))return {};
        const auto m=a.sizes()[0],k=a.sizes()[1],n=b->sizes()[1];
        const auto& dims=r->input_shapes;
        if(!m || !k || !n || dims.size()<4 || dims[0]!=m || dims[1]!=k ||
           dims[2]!=k || dims[3]!=n || r->num_external_inputs!=ops.size())return {};
        auto p=std::make_shared<RegisteredPlan>();
        if(ops.size()==3) {
            if(dims.size()==5 && dims[4]==n)p->bias=ctorch::TensorAxis{n};
            else if(dims.size()==6 && dims[4]==m && dims[5]==n)p->bias=ctorch::TensorAxis{m,n};
            else return {};
        } else if(dims.size()!=4)return {};
        p->generation=epoch;p->kernel=r->kernel;
        p->rows=m;p->cols=n;p->activation=ops.back();
        p->inputs.reserve(2);
        p->inputs.emplace_back(a.detach());
        p->inputs.emplace_back(b==&a?p->inputs[0].shallow():b->detach());
        _rdseg=RdSeg::PREWALK_START;
        return delayRegistered(std::move(p));
    }
    const auto pending=a.storage().pendingValue();
    auto* owner=dynamic_cast<RegisteredValue*>(pending.get());
    if(!owner)return {};
    auto p=owner->prefix();
    if(!p || p->generation!=epoch || a.sizes().size()!=2 ||
       p->rows!=a.sizes()[0] || p->cols!=a.sizes()[1])return {};
    if(p->inputs.size()==2 && !p->bias.empty()) {
        if(op_type!=op::Add || !b || b->sizes()!=p->bias)return {};
        // No lock is held across a read of another pending value.
        auto extended=std::make_shared<RegisteredPlan>(*p);
        extended->inputs.emplace_back(b->detach());
        _rdseg=RdSeg::PREWALK_MID;
        return delayRegistered(std::move(extended));
    }
    if(b || op_type!=p->activation)return {};
    // Recheck publication at the last consumer. An in-flight invocation
    // owns a lease, but a discarded tensor never keeps JIT code alive.
    auto kernel=p->kernel.lock();
    if(!kernel)return {};
    if(registry.generation()!=epoch)return {};
    _rdseg=RdSeg::PREWALK_END;
    ct::c3::KernelShapeInfo info;
    auto out=ct::c3::C3KernelRegistry::getInstance().executeFusedWithInputs(kernel,p->inputs,info);
    if(out.storage().empty() || out.device()!=DeviceType::kCPU || out.dtype()!=DType::kFloat ||
       out.sizes()!=a.sizes() || !out.is_contiguous())return {};
    return out;
}
#ifndef CT_DISABLE_C3
#include "C3/C3BackwardCapture.h"
void CtorchScheduler::resetRegionFusion() {
    ct::c3::RegionFusionRegistry::getInstance().invalidatePrefixes();
    // 清理所有已注册单算子及融合 JIT 内核，确保测试间“环境隔离”
    ct::c3::C3KernelRegistry::getInstance().uninstallAll();
    // 清除反向融合捕获器的所有中间状态，避免跨测试用例残留干扰
    ct::c3::C3BackwardCapture::getInstance().clear();
}
#endif // CT_DISABLE_C3
#endif // CT_DISABLE_C3
