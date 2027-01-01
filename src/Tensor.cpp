#include "AutoGrad/GradientDemand.h"
#include <vector>
#include <optional>
#include <array>
#include <span>

namespace {
// Borrowed only inside one operation. No changes to Tensor's vector references.
struct RankScratch {
    std::array<size_t, 8> local{};
    std::vector<size_t> overflow;
    std::span<size_t> zeros(size_t rank) {
        if (rank <= local.size()) return {local.data(),rank};
        overflow.resize(rank);
        return overflow;
    }
};
}

#include "AutoGrad/Nodes/BroadcastUtils.h"
/**
 * @file Tensor.cpp
 * @brief 张量类的实现
 * @author GhostFace, Beapoe
 * @date 2025/12/21
 * @version v3.1
 * @details 实现了张量类的各种方法，包括构造函数、访问器、操作、运算和自动微分等
 */
#include "../include/Tensor.h"
#include "kernels/kernels.h"
#include "../include/AutoGrad.h"
#include "../include/AutoGrad/Nodes/GradAccumulator.h"
#include "../include/AutoGrad/Nodes/TransposeNode.h"
#include "../include/AutoGrad/Nodes/SliceNode.h"
#include "../include/AutoGrad/Nodes/ReshapeNode.h"
#include "../include/AutoGrad/Nodes/ConcatNode.h"
#include "../include/AutoGrad/Nodes/SumNode.h"
#include "../include/AutoGrad/Nodes/MeanNode.h"
#include "../include/AutoGrad/Nodes/DimReduceNode.h"
#include "kernels/CPU-SIMD/ReduceSIMD.h"
#include "kernels/CPU/StableReduce.h"
#include "../include/AutoGrad/Nodes/SiLUNode.h"
#include "../include/AutoGrad/Nodes/SwiGLUNode.h"
#include "../include/ops/SiLU.h"
#include "../include/ops/SwiGLU.h"
#include "../include/Arena.h"
#include "../include/DeviceAllocator.h"
#include "../include/CtorchScheduler.h"

#include "kernels/CPU/DeferredAdd.h"
#include "AutoRegion.inc"
#include <random>
#include <cmath>
#include <cstring>
#include <climits>

namespace {
/**
 * @brief 检查 size_t 乘法是否溢出，溢出时抛出 MEMORY 异常
 */
CT_COLD void productOverflow(const char* message) {
    CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::MEMORY, message);
}

// Keep the string/exception path out of tight loops over Tensor::numel().
// The overflow test stays in place for views, empty axes and dynamic ranks.
CT_ALWAYS_FORCEINLINE size_t checked_mul(size_t a, size_t b, const char* msg) {
#if defined(__GNUC__) || defined(__clang__)
    size_t product;
    if (__builtin_mul_overflow(a,b,&product)) [[unlikely]] productOverflow(msg);
    return product;
#else
    if (a && b>SIZE_MAX/a) [[unlikely]] productOverflow(msg);
    return a*b;
#endif
}

/**
 * @brief 检查 size_t 加法是否溢出，溢出时抛出 MEMORY 异常
 */
inline size_t checked_add(size_t a, size_t b, const char *msg) {
    if (b > SIZE_MAX - a) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::MEMORY, msg);
    }
    return a + b;
}
} // namespace

/**
 * @var Tensor::global_tensor_id
 * @brief 全局张量ID计数器
 */
std::atomic<size_t> Tensor::global_tensor_id(1);

// ======================= Tensor类实现 =======================

std::shared_ptr<Node> Tensor::createGradAccumulator(const std::shared_ptr<Tensor> &self) {
    return std::make_shared<GradAccumulator>(self);
}

/**
 * @brief 设置梯度需求
 * @param key 是否需要梯度
 * @details 如果需要梯度，确保已注册到计算图
 */
void Tensor::requires_grad(bool key) {
    _autograd_meta._requires_grad = key;
    if (key && !_autograd_meta._node) {
        auto grad_accumulator = std::make_shared<GradAccumulator>(getWeakPtr());
        _autograd_meta._node  = grad_accumulator;
    }
}

// Host ABI handshake for separately built clients.
extern "C" unsigned ctorch_tensor_abi_version() noexcept { return CTORCH_ABI_VERSION; }

/**
 * @brief 获取张量的大小（元素总数量）
 * @return 张量的元素总数量
 * @details 标量张量的元素数量为1
 */
size_t Tensor::numel() const {
    const size_t rank = _shape.size();
    if (rank == 0) return 1;
    constexpr auto overflow = "Tensor numel overflow: shape product exceeds addressable memory";
    // Multiplying the first extent by one cannot overflow. Keep the remaining
    // checked operations in order, including for zero-sized dimensions.
    if (rank == 2) [[likely]] return checked_mul(_shape[0], _shape[1], overflow);
    if (rank == 1) return _shape[0];
    const size_t* dims = _shape.data();
    size_t prod = dims[0];
    for (size_t i = 1; i < rank; ++i) {
        prod = checked_mul(prod, dims[i], overflow);
    }
    return prod;
}

/**
 * @brief 获取张量的步幅（单个维度）
 * @param dim 维度索引
 * @return 该维度的步幅
 * @throw std::out_of_range 如果维度索引超出范围
 */
size_t Tensor::stride(int dim) const {
    if (dim < 0) {
        dim += static_cast<int>(_strides.size());
    }
    if (dim < 0 || dim >= static_cast<int>(_strides.size())) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION, "无效维度");
    }
    return _strides[dim];
}

/**
 * @brief 获取张量的维度大小
 * @param dim 维度索引
 * @return 该维度的大小
 * @throw std::out_of_range 如果维度索引超出范围
 */
size_t Tensor::size(int dim) const {
    if (dim < 0) {
        dim += static_cast<int>(_shape.size());
    }
    if (dim < 0 || dim >= static_cast<int>(_shape.size())) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION, "无效维度");
    }
    return _shape[dim];
}

/**
 * @brief 计算步幅 (基于行优先顺序)
 * @details 对于标量张量，没有步幅；对于多维张量，从最后一个维度开始计算步幅
 */
void Tensor::computeStrides() {
    _strides.resize(_shape.size());
    if (_shape.empty()) {
        return;
    }
    _strides.back() = 1;
    for (int i = static_cast<int>(_shape.size()) - 2; i >= 0; --i) {
        _strides[i] =
            checked_mul(_strides[i + 1], _shape[i + 1],
                        "Tensor stride overflow: stride product exceeds addressable memory");
    }
}

/**
 * @brief 计算存储中的索引
 * @param indices 多维索引
 * @return 存储中的一维索引
 * @throw std::invalid_argument 如果索引维度与张量维度不匹配
 */
size_t Tensor::computeStorageIndex(std::initializer_list<size_t> indices) const {
    if (indices.size() != _shape.size()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "索引维度与张量维度不匹配");
    }
    size_t index    = 0;
    auto indices_it = indices.begin();
    auto strides_it = _strides.begin();
    for (; indices_it != indices.end() && strides_it != _strides.end();
         ++indices_it, ++strides_it) {
        size_t term =
            checked_mul(*indices_it, *strides_it,
                        "Tensor storage index overflow: index term exceeds addressable memory");
        index = checked_add(
            index, term,
            "Tensor storage index overflow: accumulated index exceeds addressable memory");
    }
    return checked_add(index, _storage_offset,
                       "Tensor storage index overflow: offset exceeds addressable memory");
}

// 检查数据类型是否匹配
template <typename T> void Tensor::checkDType() const {
    if constexpr (std::is_same_v<T, float>) {
        if (_dtype != DType::kFloat) {
            CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                        "期望float dtype");
        }
    } else if constexpr (std::is_same_v<T, double>) {
        if (_dtype != DType::kDouble) {
            CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                        "期望double dtype");
        }
    } else if constexpr (std::is_same_v<T, int32_t>) {
        if (_dtype != DType::kInt) {
            CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                        "期望int dtype");
        }
    } else if constexpr (std::is_same_v<T, int64_t>) {
        if (_dtype != DType::kLong) {
            CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                        "期望long dtype");
        }
    } else if constexpr (std::is_same_v<T, bool>) {
        if (_dtype != DType::kBool) {
            CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                        "期望bool dtype");
        }
    }
}

// 获取标量值
template <typename T> T Tensor::item() const {
    if (numel() != 1) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::TENSOR_STATE,
                                    "张量不是标量");
    }

    // data_read() 在 MPS 路径会自动同步，无需在这里重复 flush。
    const T *data_ptr = data_read<T>();
    if (!data_ptr) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::TENSOR_STATE,
                                    "张量数据为null");
    }
    return data_ptr[0];
}

// 显式实例化常用的item()模板
template float Tensor::item<float>() const;
template double Tensor::item<double>() const;
template int32_t Tensor::item<int32_t>() const;
template int64_t Tensor::item<int64_t>() const;
template bool Tensor::item<bool>() const;

void Tensor::check_inplace_safe_(const char *op_name) const {
    if (requires_grad()) {
        std::string msg = std::string(op_name) +
                          "(): in-place 操作不支持 requires_grad=true 的张量，" +
                          "请先 detach() 或 set_requires_grad(false)";
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::TENSOR_STATE, msg);
    }
}

// 索引操作
Tensor Tensor::operator[](size_t index) const {
    // 简单实现，仅支持1D张量
    if (_shape.size() != 1) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "索引操作符仅支持1D张量");
    }
    if (index >= _shape[0]) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION, "索引越界");
    }

    Tensor result(*this);
    result._shape          = {1};
    result._strides        = {0};
    result._storage_offset = checked_add(
        result._storage_offset, checked_mul(index, _strides[0], "Tensor index offset overflow"),
        "Tensor storage offset overflow");
    // 构造期校验：view 一旦构造完成，其 storage_offset 在整个生命周期内保持合法，
    // 因此只需在此处校验一次，避免 data_read()/data_write() 每次访问重复检查。
    if (result._storage_offset >= result._storage.size()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::MEMORY,
                                    "view storage offset 超出存储范围");
    }

    if (AutoGrad::EnableGrad && requires_grad()) {
        result.requires_grad(true);

        auto result_ptr = std::make_shared<Tensor>(result);
        std::weak_ptr<Tensor> result_weak = result_ptr;

        Arena &arena = Arena::getInstance();
        if (getRelatedNode() == nullptr) {
            setRelatedNode(arena.invoke<GradAccumulator>(getWeakPtr()));
        }
        getRelatedNode()->increase();
        std::vector<std::shared_ptr<Node>> upStream;
        upStream.push_back(getRelatedNode());
        std::vector<Tensor> inputs;
        inputs.push_back(saveForBackward(*this));
        const auto node = arena.invoke<SliceNode>(0, index, 1, std::move(upStream),
                                                  std::move(inputs), result_weak);
        if (node != nullptr && result_ptr) {
            result.setRelatedNode(node);
            node->setResultOwner(result_ptr);
        }
    }

    return result;
}

// 创建一个新的张量，形状相同，数据不同
namespace {
// A layout conversion preserves logical indices. Only floating casts change the VJP dtype.
class LayoutNode final : public Node {
public:
    using Node::Node;
    std::vector<GradPack> backward(const std::vector<Tensor>& grads) override {
        if (grads.empty()) return {};
        const auto& input = _inputs.front();
        Tensor g = grads.front().contiguous();
        if (g.dtype() != input.dtype()) g = g.to(input.dtype());
        if (g.device() != input.device()) g = g.to(input.device());
        if (g.shape() != input.shape()) g = g.reshapeNoGrad(input.shape());
        return {GradPack{_upStreamNodes.front(), {g}, 0}};
    }
};
} // namespace

void Tensor::connectLayout(Tensor& result) const {
    auto floating = [](DType d){return d == DType::kFloat || d == DType::kDouble;};
    if (!AutoGrad::EnableGrad || !requires_grad() || !floating(_dtype) || !floating(result._dtype)) {
        result._autograd_meta._requires_grad = false;
        result.detach_autograd();
        return;
    }
    auto& arena = Arena::getInstance();
    if (!getRelatedNode()) setRelatedNode(arena.invoke<GradAccumulator>(getWeakPtr()));
    auto owner = std::make_shared<Tensor>(result);
    std::vector<Tensor> saved;
    saved.push_back(saveForBackward(*this));
    auto node = arena.invoke<LayoutNode>(
        std::vector<std::shared_ptr<Node>>{getRelatedNode()},
        std::move(saved), std::weak_ptr<Tensor>(owner));
    getRelatedNode()->increase();
    node->setResultOwner(std::move(owner));
    result._autograd_meta._requires_grad = true;
    result.setRelatedNode(std::move(node));
}

Tensor Tensor::clone() const {
    Tensor result = _lazy ? contiguousRaw() : detach();
    connectLayout(result);
    return result;
}

Tensor Tensor::to(DType dtype) const {
    if (_dtype == dtype) {
        Tensor result(*this);
        connectLayout(result);
        return result;
    }
    if (!is_contiguous()) return contiguous().to(dtype);

    Tensor result(ShapeTag{}, _shape, dtype, _device);
    size_t n = numel();

    auto convert = [&](auto src_data) {
        if (!src_data)
            return;
        if (dtype == DType::kFloat) {
            float *dst = result.data_write<float>();
            if (dst) {
                for (size_t i = 0; i < n; ++i) {
                    dst[i] = static_cast<float>(src_data[i]);
                }
            }
        } else if (dtype == DType::kDouble) {
            double *dst = result.data_write<double>();
            if (dst) {
                for (size_t i = 0; i < n; ++i) {
                    dst[i] = static_cast<double>(src_data[i]);
                }
            }
        } else if (dtype == DType::kInt) {
            int32_t *dst = result.data_write<int32_t>();
            if (dst) {
                for (size_t i = 0; i < n; ++i) {
                    dst[i] = static_cast<int32_t>(src_data[i]);
                }
            }
        } else if (dtype == DType::kLong) {
            int64_t *dst = result.data_write<int64_t>();
            if (dst) {
                for (size_t i = 0; i < n; ++i) {
                    dst[i] = static_cast<int64_t>(src_data[i]);
                }
            }
        } else if (dtype == DType::kBool) {
            bool *dst = result.data_write<bool>();
            if (dst) {
                for (size_t i = 0; i < n; ++i) {
                    dst[i] = static_cast<bool>(src_data[i]);
                }
            }
        }
    };

    switch (_dtype) {
    case DType::kFloat:
        convert(this->data_read<float>());
        break;
    case DType::kDouble:
        convert(this->data_read<double>());
        break;
    case DType::kInt:
        convert(this->data_read<int32_t>());
        break;
    case DType::kLong:
        convert(this->data_read<int64_t>());
        break;
    case DType::kBool:
        convert(this->data_read<bool>());
        break;
    default:
        break;
    }

    connectLayout(result);
    return result;
}

// 转置张量
Tensor Tensor::transposeNoGrad(int dim0, int dim1) const {
    // 检查维度索引是否有效
    if (dim0 < 0 || dim0 >= static_cast<int>(_shape.size()) || dim1 < 0 ||
        dim1 >= static_cast<int>(_shape.size())) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "转置维度索引超出范围");
    }

    Tensor result(SavedTag{}, *this);
    std::swap(result._shape[dim0], result._shape[dim1]);
    std::swap(result._strides[dim0], result._strides[dim1]);
    return result;
}

Tensor Tensor::transpose(int dim0, int dim1) const {
    Tensor result = transposeNoGrad(dim0, dim1);

    // [Fix 2026-09-16] 补上 autograd 节点注册。
    //
    // 旧实现只有上面那三行（拷贝构造 + 交换 shape/strides）：拷贝构造会把副本的
    // autograd 节点替换为新建的 GradAccumulator（见 Tensor(const Tensor&)），
    // 副本与上游就此断开 —— 任何转置之后的梯度恒为零，且不报错。
    // 与之配套的是：AutoGrad/Nodes 下也一直没有 TransposeNode。
    //
    // 转置前向是纯元数据操作（只换 shape/strides），不需要调度器参与，
    // 因此这里不走 AutoGrad::dispatch<op::...>，只补一个反向节点。
    // 这样也避免了新增 op 枚举项 —— 那会触及 op 顺序与 kCount 静态断言两条红线。
    if (AutoGrad::EnableGrad && requires_grad()) {
        result.requires_grad(true);

        auto result_ptr = std::make_shared<Tensor>(result);
        std::weak_ptr<Tensor> result_weak = result_ptr;

        Arena &arena = Arena::getInstance();
        if (getRelatedNode() == nullptr) {
            setRelatedNode(arena.invoke<GradAccumulator>(getWeakPtr()));
        }
        // [Fix 2026-09-17] 对齐 DataCore::registerNode：无条件 increase 一次。
        // requires_grad(true) 会预先建好 GradAccumulator，而该节点的
        // _count/_dependencies 均从 0 起算，引用计数必须由这里补上，
        // 否则 restore() 之后计数偏低、二次 backward 时被提前摘出队列。
        // 写成无条件形式（而非「仅在复用已有节点时 increase」）是为了与框架
        // 主路径保持同一语义，避免两条分支随演化漂移。
        getRelatedNode()->increase();

        std::vector<std::shared_ptr<Node>> upStream;
        upStream.push_back(getRelatedNode());
        std::vector<Tensor> inputs;
        inputs.push_back(saveForBackward(*this));

        const auto node = arena.invoke<TransposeNode>(dim0, dim1, std::move(upStream),
                                                      std::move(inputs), result_weak);
        if (node && result_ptr) {
            result.setRelatedNode(node);
            node->setResultOwner(result_ptr);
        }
    }

    return result;
}

bool Tensor::is_contiguous() const {
    if (_strides.empty() || _strides.size() != _shape.size()) {
        return true;  // 无 stride 信息 → 视为连续(与历史行为一致)
    }
    size_t acc = 1;
    for (size_t i = _shape.size(); i-- > 0;) {
        if (_strides[i] != acc) return false;
        acc *= _shape[i];
    }
    return true;
}

Tensor Tensor::contiguous() const {
    Tensor result = contiguousRaw();
    connectLayout(result);
    return result;
}

Tensor Tensor::contiguousRaw() const {
    if (is_contiguous() && _storage_offset == 0 && !_lazy) return *this;

    // 按 strides 逐元素物化(含 _storage_offset 并触发 lazy 物化)。
    Tensor result(ShapeTag{}, _shape, _dtype, _device, false);
    const size_t n = numel();
    if (n == 0) return result;
    RankScratch scratch;
    auto coord = scratch.zeros(_shape.size());

    auto materialize = [&](auto* dst, const auto* src) {
        if (!src) return;
        // data_read already applied the offset. Keep independent storage.
        if (_device==DeviceType::kCPU && is_contiguous() && check_storage_offset()) {
            std::copy_n(src,n,dst);
            return;
        }
        for (size_t lin = 0; lin < n; ++lin) {
            size_t off = 0;
            for (size_t d = 0; d < coord.size(); ++d) off += coord[d] * _strides[d];
            dst[lin] = src[off];
            for (int d = static_cast<int>(coord.size()) - 1; d >= 0; --d) {
                if (++coord[d] < _shape[d]) break;
                coord[d] = 0;
            }
        }
    };

    if (_dtype == DType::kDouble) {
        materialize(result.data_write<double>(), this->data_read<double>());
    } else if (_dtype == DType::kInt) {
        materialize(result.data_write<int32_t>(), this->data_read<int32_t>());
    } else if (_dtype == DType::kLong) {
        materialize(result.data_write<int64_t>(), this->data_read<int64_t>());
    } else if (_dtype == DType::kBool) {
        materialize(result.data_write<bool>(), this->data_read<bool>());
    } else {
        materialize(result.data_write<float>(), this->data_read<float>());
    }
    return result;
}

// [Fix 2026-09-10 §4.95 P1-03] move 后原地 rebind 节点弱引用(虚函数, 派发到
// GradAccumulator::rebind 或 Node::rebind 基类默认实现)
void Tensor::rebindAutogradNode(const std::shared_ptr<Node>& node,
                                const std::shared_ptr<Tensor>& self) {
    if (node) node->rebind(self);
}

// 转置张量（二维情况）
Tensor Tensor::t() const { return transpose(0, 1); }

// 重塑张量形状
Tensor Tensor::reshape(std::initializer_list<size_t> new_shape) const {
    return reshape(std::vector<size_t>(new_shape));
}

// 重塑张量形状（零拷贝视图，不注册 autograd 节点）
Tensor Tensor::reshapeNoGrad(const std::vector<size_t> &new_shape) const {
    size_t new_numel = 1;
    for (size_t dim : new_shape) {
        new_numel =
            checked_mul(new_numel, dim,
                        "Tensor reshape overflow: new shape product exceeds addressable memory");
    }
    if (new_numel != numel()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "新形状元素数量不同");
    }

    // [Fix 2026-09-17] 拒绝非连续输入。
    //
    // 旧实现只做「拷贝构造 + 改 _shape + computeStrides()」：computeStrides 按紧凑
    // 布局重算步长，而若非连续视图（切片 / 转置的结果）其存储布局与紧凑布局不一致，
    // 得到的张量形状正确、但按新步长读取会拿到错乱数据，且不报错。
    // 这里改为显式拒绝，由调用方决定是否先做 contiguous()。
    if (!is_contiguous()) {
        CtorchError::throwException(
            ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
            "reshape: 输入非连续（步长与紧凑布局不符）。请先调用 contiguous() 再重塑。");
    }

    Tensor result(SavedTag{}, *this);
    result._shape = new_shape;
    result.computeStrides();
    return result;
}

Tensor Tensor::reshape(const std::vector<size_t> &new_shape) const {
    Tensor result = reshapeNoGrad(new_shape);

    // [Fix 2026-09-17] 补上 autograd 节点注册。
    //
    // 与 slice_dim0 同类：旧实现只有 reshapeNoGrad 那几行（拷贝构造 + 改元数据），
    // 拷贝构造会把副本的 autograd 节点替换为新建的 GradAccumulator，副本与上游
    // 就此断开 —— 重塑之后梯度恒为零且不报错。AutoGrad/Nodes 下也一直没有
    // ReshapeNode。
    //
    // 重塑前向是纯元数据操作，不需要调度器参与，因此不走 AutoGrad::dispatch，
    // 只补一个反向节点；这样也避免新增 op 枚举项。
    if (AutoGrad::EnableGrad && requires_grad()) {
        result.requires_grad(true);

        auto result_ptr = std::make_shared<Tensor>(result);
        std::weak_ptr<Tensor> result_weak = result_ptr;

        Arena &arena = Arena::getInstance();
        if (getRelatedNode() == nullptr) {
            setRelatedNode(arena.invoke<GradAccumulator>(getWeakPtr()));
        }
        // [Fix 2026-09-17] 对齐 DataCore::registerNode：无条件 increase 一次。
        // requires_grad(true) 会预先建好 GradAccumulator，而该节点的
        // _count/_dependencies 均从 0 起算，引用计数必须由这里补上，
        // 否则 restore() 之后计数偏低、二次 backward 时被提前摘出队列。
        // 写成无条件形式（而非「仅在复用已有节点时 increase」）是为了与框架
        // 主路径保持同一语义，避免两条分支随演化漂移。
        getRelatedNode()->increase();

        std::vector<std::shared_ptr<Node>> upStream;
        upStream.push_back(getRelatedNode());
        std::vector<Tensor> inputs;
        inputs.push_back(saveForBackward(*this));

        const auto node = arena.invoke<ReshapeNode>(sizes(), std::move(upStream),
                                                    std::move(inputs), result_weak);
        if (node && result_ptr) {
            result.setRelatedNode(node);
            node->setResultOwner(result_ptr);
        }
    }

    return result;
}

// 沿任意维切片（零拷贝视图，不注册 autograd 节点）
Tensor Tensor::sliceNoGrad(int dim, size_t start, size_t size) const {
    if (_shape.empty()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "slice: 标量张量无法切片");
    }
    if (dim < 0 || dim >= static_cast<int>(_shape.size())) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "slice: 维度越界");
    }
    const auto d = static_cast<size_t>(dim);
    if (start + size > _shape[d]) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "slice: 索引越界");
    }

    Tensor result(*this);
    result._shape[d] = size;
    // 关键：strides 保持不变（不像 reshape 那样重算）。
    // 切片不改变各维之间的排布方式，只截取其中一个维度的区间，
    // 因此对非连续输入同样正确，也无需 compact 布局假设。
    const size_t stride_d = _strides.empty() ? 1 : _strides[d];
    result._storage_offset = _storage_offset + start * stride_d;
    return result;
}

Tensor Tensor::slice_dim0NoGrad(size_t start, size_t size) const {
    return sliceNoGrad(0, start, size);
}

Tensor Tensor::slice(int dim, size_t start, size_t size) const {
    Tensor result = sliceNoGrad(dim, start, size);

    // [Fix 2026-09-17] 补上 autograd 节点注册。
    //
    // 旧实现只有「拷贝构造 + 改 shape/strides/offset」：拷贝构造会把副本的
    // autograd 节点替换为新建的 GradAccumulator（见 Tensor(const Tensor&)），
    // 副本与上游就此断开 —— 任何切片之后的梯度恒为零，且不报错。
    // 与之配套的是：AutoGrad/Nodes 下也一直没有 SliceNode。
    //
    // 切片前向是纯元数据操作（只改 shape 与该维存储偏移、不重算 strides），
    // 不需要调度器参与，因此这里不走 AutoGrad::dispatch<op::...>，只补一个反向
    // 节点。这样也避免了新增 op 枚举项 —— 那会触及 op 顺序与 kCount 静态断言
    // 两条红线。
    if (AutoGrad::EnableGrad && requires_grad()) {
        result.requires_grad(true);

        auto result_ptr = std::make_shared<Tensor>(result);
        std::weak_ptr<Tensor> result_weak = result_ptr;

        Arena &arena = Arena::getInstance();
        if (getRelatedNode() == nullptr) {
            setRelatedNode(arena.invoke<GradAccumulator>(getWeakPtr()));
        }
        // [Fix 2026-09-17] 对齐 DataCore::registerNode：无条件 increase 一次。
        // requires_grad(true) 会预先建好 GradAccumulator，而该节点的
        // _count/_dependencies 均从 0 起算，引用计数必须由这里补上，
        // 否则 restore() 之后计数偏低、二次 backward 时被提前摘出队列。
        // 写成无条件形式（而非「仅在复用已有节点时 increase」）是为了与框架
        // 主路径保持同一语义，避免两条分支随演化漂移。
        getRelatedNode()->increase();

        std::vector<std::shared_ptr<Node>> upStream;
        upStream.push_back(getRelatedNode());
        std::vector<Tensor> inputs;
        inputs.push_back(saveForBackward(*this));

        const auto node = arena.invoke<SliceNode>(dim, start, size, std::move(upStream),
                                                  std::move(inputs), result_weak);
        if (node && result_ptr) {
            result.setRelatedNode(node);
            node->setResultOwner(result_ptr);
        }
    }

    return result;
}

Tensor Tensor::slice_dim0(size_t start, size_t size) const {
    return slice(0, start, size);
}

Tensor Tensor::concatNoGrad(const Tensor &other, int dim) const {
    if (_shape.empty() || other._shape.empty()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "concat: 标量张量无法拼接");
    }
    if (_shape.size() != other._shape.size()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "concat: 两个张量的维度数不一致");
    }
    if (dim < 0 || dim >= static_cast<int>(_shape.size())) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "concat: 维度越界");
    }
    const auto d = static_cast<size_t>(dim);
    for (size_t i = 0; i < _shape.size(); ++i) {
        if (i != d && _shape[i] != other._shape[i]) {
            CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                        "concat: 除拼接维外形状不一致");
        }
    }
    if (_dtype != other._dtype) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                    "concat: dtype 不一致");
    }
    if (_device != other._device) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DEVICE_COMPAT,
                                    "concat: device 不一致");
    }

    std::vector<size_t> out_shape = _shape;
    out_shape[d] = _shape[d] + other._shape[d];
    Tensor result(ShapeTag{}, out_shape, _dtype, _device, false);

    const size_t a_len = _shape[d];
    const size_t b_len = other._shape[d];
    if (result.numel() == 0) {
        return result;
    }

    // 拼接可视作「外层 x dim 维 x 内层」的三段块结构（与切片同构）：
    //   outer = Π shape[0..dim)       —— 该维之前的维度乘积
    //   inner = Π shape[dim+1..end)   —— 该维之后的维度乘积
    // 每个外层块在输出中占据 (a_len + b_len) * inner 个连续元素，
    // 其中前 a_len * inner 个来自 a、其后 b_len * inner 个来自 b。
    size_t outer = 1;
    for (size_t i = 0; i < d; ++i) {
        outer *= _shape[i];
    }
    size_t inner = 1;
    for (size_t i = d + 1; i < _shape.size(); ++i) {
        inner *= _shape[i];
    }

    // 非连续输入先物化：块拷贝假设每个外层块在内存中连续，
    // 只有连续张量满足该假设（contiguous 对已连续张量直接返回自身副本）。
    const Tensor a_buf = is_contiguous() ? Tensor() : contiguousRaw();
    const Tensor b_buf = other.is_contiguous() ? Tensor() : other.contiguousRaw();
    const Tensor &a = is_contiguous() ? *this : a_buf;
    const Tensor &b = other.is_contiguous() ? other : b_buf;

    const size_t a_block = a_len * inner;
    const size_t b_block = b_len * inner;
    const size_t out_block = a_block + b_block;

    auto copy_blocks = [&](auto *dst, const auto *src_a, const auto *src_b) {
        for (size_t o = 0; o < outer; ++o) {
            auto *base = dst + o * out_block;
            std::copy(src_a + o * a_block, src_a + o * a_block + a_block, base);
            std::copy(src_b + o * b_block, src_b + o * b_block + b_block, base + a_block);
        }
    };

    if (_dtype == DType::kDouble) {
        copy_blocks(result.data_write<double>(), a.data<double>(), b.data<double>());
    } else {
        copy_blocks(result.data_write<float>(), a.data<float>(), b.data<float>());
    }

    return result;
}

Tensor Tensor::concat(const Tensor &other, int dim) const {
    Tensor result = concatNoGrad(other, dim);

    // [Fix 2026-09-17] 与 slice / reshape 同属纯元数据之外的「数据搬运」算子：
    // 前向需要 dim 参数，而 AutoGrad::dispatch 的双输入 kernel 签名固定为 (a, b)，
    // 无法携带；数据搬运本身也无需调度器参与。因此这里只补一个反向节点
    // （ConcatNode 的反向 = 沿 dim 把梯度切回两段），不新增 op 枚举项 ——
    // 那会触及 op 顺序与 kCount 静态断言两条红线。
    if (AutoGrad::EnableGrad && (requires_grad() || other.requires_grad())) {
        result.requires_grad(true);

        auto result_ptr = std::make_shared<Tensor>(result);
        std::weak_ptr<Tensor> result_weak = result_ptr;

        Arena &arena = Arena::getInstance();

        // 两个上游各自补齐 GradAccumulator 并各自 increase 一次引用计数 ——
        // 与 DataCore::registerNode 的双输入处理同一语义（引用计数从 0 起算，
        // 必须由注册侧补上）。不需要梯度的上游在 upStreamNodes 中占位 nullptr，
        // 反向遍历端会跳过。
        std::vector<std::shared_ptr<Node>> upStream;
        upStream.reserve(2);
        for (const Tensor *in : {this, &other}) {
            if (in->requires_grad()) {
                if (in->getRelatedNode() == nullptr) {
                    in->setRelatedNode(arena.invoke<GradAccumulator>(in->getWeakPtr()));
                }
                upStream.push_back(in->getRelatedNode());
            } else {
                upStream.push_back(nullptr);
            }
        }

        for (auto &up : upStream) {
            if (up != nullptr) {
                up->increase();
            }
        }

        std::vector<Tensor> inputs;
        inputs.reserve(2);
        inputs.push_back(saveForBackward(*this));
        inputs.push_back(saveForBackward(other));

        const auto node = arena.invoke<ConcatNode>(dim, _shape[static_cast<size_t>(dim)],
                                                   std::move(upStream), std::move(inputs),
                                                   result_weak);
        if (node && result_ptr) {
            result.setRelatedNode(node);
            node->setResultOwner(result_ptr);
        }
    }

    return result;
}

/**
 * @brief 广播张量到指定形状
 * @details 实现标准的NumPy风格广播规则，支持完整的广播逻辑
 * @param shape 目标形状
 * @return 广播后的张量
 * @throw CtorchError 如果广播目标形状为空
 * @throw CtorchError 如果广播形状不兼容
 */
namespace {
class BroadcastNode final : public Node {
public:
    using Node::Node;
    std::vector<GradPack> backward(const std::vector<Tensor>& grads) override {
        if (grads.empty()) return {};
        const auto& shape = _inputs.front().sizes();
        const auto& incoming = grads.front();
        const auto axes = ctorch::autograd::compute_broadcast_reduce_dims(shape, incoming.sizes());
        // sum reads dense CPU views directly, including a nonzero storage offset.
        // Keep the existing owned copy for no-reduction and device fallbacks.
        const bool direct = !axes.empty() && incoming.device()==DeviceType::kCPU &&
                            incoming.dtype()==DType::kFloat && incoming.is_contiguous() &&
                            incoming.check_storage_offset() && !incoming.lazyMaterializer();
        Tensor g = direct ? incoming.sum(axes,true) : incoming.contiguous();
        if (!direct && !axes.empty()) g = g.sum(axes,true);
        std::vector<GradPack> result;
        ct::autograd::detail::emit(*this,result,0,g.reshapeNoGrad(shape));
        return result;
    }
};
} // namespace

Tensor Tensor::broadcast_to(const std::vector<size_t> &shape) const {
    // 实现标准的NumPy风格广播规则

    // 步骤1：检查输入形状是否有效
    if (shape.size() < _shape.size()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "broadcast_to cannot discard input dimensions");
    }

    const auto& target_shape = shape;
    RankScratch padded;
    std::span<const size_t> current_shape(_shape);
    if (shape.size() != _shape.size()) {
        auto dims = padded.zeros(shape.size());
        std::fill_n(dims.begin(), shape.size()-_shape.size(), size_t{1});
        std::copy(_shape.begin(), _shape.end(), dims.end()-_shape.size());
        current_shape = dims;
    }

    // 步骤3：检查广播是否可行
    for (size_t i = 0; i < current_shape.size(); ++i) {
        if (current_shape[i] != target_shape[i] && current_shape[i] != 1) {
            std::ostringstream oss;
            oss << "广播形状不兼容: 当前形状 [";
            for (size_t j = 0; j < current_shape.size(); ++j) {
                if (j > 0)
                    oss << ", ";
                oss << current_shape[j];
            }
            oss << "], 目标形状 [";
            for (size_t j = 0; j < target_shape.size(); ++j) {
                if (j > 0)
                    oss << ", ";
                oss << target_shape[j];
            }
            oss << "], 在维度 " << i << " 不兼容 (当前: " << current_shape[i]
                << ", 目标: " << target_shape[i] << ")";
            CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION, oss.str());
        }
    }

    // Materialize the source only for data access. Keep the edge to the original view.
    std::optional<Tensor> dense;
    if (!is_contiguous() || _storage_offset != 0 || _lazy) dense.emplace(contiguousRaw());
    const Tensor& src = dense ? *dense : *this;

    auto attach = [&](Tensor& result) {
        if (AutoGrad::EnableGrad && requires_grad()) {
            auto& arena = Arena::getInstance();
            if (!getRelatedNode()) setRelatedNode(arena.invoke<GradAccumulator>(getWeakPtr()));
            auto owner = std::make_shared<Tensor>(result);
            owner->set_requires_grad(true);
            result.set_requires_grad(true);
            std::vector<Tensor> saved;
            saved.emplace_back(saveForBackward(*this));
            auto node = arena.invoke<BroadcastNode>(
                std::vector<std::shared_ptr<Node>>{getRelatedNode()},
                std::move(saved), std::weak_ptr<Tensor>(owner));
            getRelatedNode()->increase();
            result.setRelatedNode(node);
            node->setResultOwner(owner);
        }
    };
#if defined(CT_ENABLE_MLIR) && !defined(CT_DISABLE_C3)
    if (_device==DeviceType::kCPU && _dtype==DType::kFloat && shape.size()==2 &&
        current_shape[0]==1 && current_shape[1]==shape[1] && shape[0]>1 && shape[1] &&
        ct::c3::automatic::enabled()) {
        checked_mul(checked_mul(shape[0],shape[1],"broadcast row elements"),sizeof(float),"broadcast row bytes");
        Tensor result=ct::c3::automatic::repeatRow(src,shape);
        attach(result);
        return result;
    }
#endif
    // Every CPU broadcast branch fills the entire destination.
    Tensor result(ShapeTag{}, shape, _dtype, _device, _device != DeviceType::kCPU);

    size_t src_numel = numel();
    size_t dst_numel = result.numel();

#ifdef __APPLE__
    if (_device == DeviceType::kMPS) {
        MPS_flush_wait(true);
    }
#endif

    if (src_numel == 1) {
        size_t elem_size       = dtypeSize(_dtype);
        size_t src_byte_offset = checked_mul(src._storage_offset, elem_size,
                                             "Tensor broadcast_to source byte offset overflow");
        const char *src_ptr    = src._storage.data<char>() + src_byte_offset;
        char *dst_ptr          = result._storage.data<char>();
        for (size_t i = 0; i < dst_numel; ++i) {
            std::memcpy(dst_ptr + i * elem_size, src_ptr, elem_size);
        }
        if (_device == DeviceType::kMPS) {
            size_t dst_bytes =
                checked_mul(dst_numel, elem_size, "Tensor broadcast_to destination bytes overflow");
            MPS_markBufferModified(static_cast<void *>(dst_ptr), dst_bytes);
        }
    } else {
        // src is dense. Leading padded axes always use index zero.
        const auto& src_strides = src.strides();
        const size_t padding = current_shape.size() - src_strides.size();

        size_t elem_size       = dtypeSize(_dtype);
        size_t src_byte_offset = checked_mul(src._storage_offset, elem_size,
                                             "Tensor broadcast_to source byte offset overflow");
        const char *src_base   = src._storage.data<char>() + src_byte_offset;
        char *dst_base         = result._storage.data<char>();

        // Dense suffix repeated along leading singleton axes. Keep owned output and autograd.
        size_t first = 0;
        while (first < current_shape.size() && current_shape[first] == 1) ++first;
        if (_device == DeviceType::kCPU && dst_numel && src_numel &&
            std::equal(current_shape.begin()+first, current_shape.end(), target_shape.begin()+first)) {
            const auto bytes = checked_mul(src_numel, elem_size, "broadcast block bytes");
            for (size_t i=0; i<dst_numel; i+=src_numel)
                std::memcpy(dst_base+i*elem_size, src_base, bytes);
        } else if (_device == DeviceType::kCPU && current_shape.size()==2 &&
                   current_shape[0]==target_shape[0] && current_shape[1]==1 && dst_numel) {
            for (size_t row=0; row<src_numel; ++row) {
                auto* dst = dst_base + row*target_shape[1]*elem_size;
                const auto* value = src_base + row*elem_size;
                for (size_t col=0; col<target_shape[1]; ++col)
                    std::memcpy(dst+col*elem_size, value, elem_size);
            }
        } else for (size_t i = 0; i < dst_numel; ++i) {
            size_t temp = i;
            size_t src_idx = 0;
            // Decode each coordinate directly, avoiding one heap allocation per output element.
            for (size_t j = target_shape.size(); j-- > 0;) {
                const size_t coordinate = temp % target_shape[j];
                temp /= target_shape[j];
                const size_t idx = current_shape[j] == 1 ? 0 : coordinate;
                const size_t term = checked_mul(idx, j < padding ? size_t{0} : src_strides[j-padding],
                                                "Tensor broadcast_to index term overflow");
                src_idx = checked_add(src_idx, term,
                                      "Tensor broadcast_to index accumulation overflow");
            }

            if (src_idx >= src_numel) {
                CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                            "广播时源索引越界");
            }

            std::memcpy(dst_base + i * elem_size, src_base + src_idx * elem_size, elem_size);
        }
        if (_device == DeviceType::kMPS) {
            size_t dst_bytes =
                checked_mul(dst_numel, elem_size, "Tensor broadcast_to destination bytes overflow");
            MPS_markBufferModified(static_cast<void *>(dst_base), dst_bytes);
        }
    }

    attach(result);
    return result;
}

// 零初始化张量
void Tensor::zero() {
    // MPS kernel 目前仅支持 float32；非 float 类型或 CPU 路径直接在 host 侧 memset
    if (_device == DeviceType::kMPS && _dtype == DType::kFloat) {
        Zero_MPS_kernel(*this);
        return;
    }
    size_t count = numel();
    auto for_each_element = [this, count](auto fn) {
        if (is_contiguous()) {
            for (size_t i = 0; i < count; ++i) fn(i);
        } else {
            RankScratch scratch;
            auto coord = scratch.zeros(_shape.size());
            for (size_t lin = 0; lin < count; ++lin) {
                size_t off = 0;
                for (size_t d = 0; d < coord.size(); ++d) off += coord[d] * _strides[d];
                fn(off);
                for (int d = static_cast<int>(coord.size()) - 1; d >= 0; --d) {
                    if (++coord[d] < _shape[d]) break;
                    coord[d] = 0;
                }
            }
        }
    };

    switch (_dtype) {
    case DType::kFloat: {
        float *ptr = data_write<float>();
        if (ptr) {
            if (is_contiguous()) std::memset(ptr, 0, count * sizeof(float));
            else for_each_element([ptr](size_t off) { ptr[off] = 0.0f; });
        }
        break;
    }
    case DType::kDouble: {
        double *ptr = data_write<double>();
        if (ptr) {
            if (is_contiguous()) std::memset(ptr, 0, count * sizeof(double));
            else for_each_element([ptr](size_t off) { ptr[off] = 0.0; });
        }
        break;
    }
    case DType::kInt: {
        int32_t *ptr = data_write<int32_t>();
        if (ptr) {
            if (is_contiguous()) std::memset(ptr, 0, count * sizeof(int32_t));
            else for_each_element([ptr](size_t off) { ptr[off] = 0; });
        }
        break;
    }
    case DType::kLong: {
        int64_t *ptr = data_write<int64_t>();
        if (ptr) {
            if (is_contiguous()) std::memset(ptr, 0, count * sizeof(int64_t));
            else for_each_element([ptr](size_t off) { ptr[off] = 0; });
        }
        break;
    }
    case DType::kBool: {
        bool *ptr = data_write<bool>();
        if (ptr) {
            if (is_contiguous()) std::memset(ptr, 0, count * sizeof(bool));
            else for_each_element([ptr](size_t off) { ptr[off] = false; });
        }
        break;
    }
    default:
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                    "zero(): 未知数据类型");
    }
}

// 一初始化张量
void Tensor::ones() {
    size_t count = numel();
    auto for_each_element = [this, count](auto fn) {
        if (is_contiguous()) {
            for (size_t i = 0; i < count; ++i) fn(i);
        } else {
            RankScratch scratch;
            auto coord = scratch.zeros(_shape.size());
            for (size_t lin = 0; lin < count; ++lin) {
                size_t off = 0;
                for (size_t d = 0; d < coord.size(); ++d) off += coord[d] * _strides[d];
                fn(off);
                for (int d = static_cast<int>(coord.size()) - 1; d >= 0; --d) {
                    if (++coord[d] < _shape[d]) break;
                    coord[d] = 0;
                }
            }
        }
    };

    if (_dtype == DType::kFloat) {
        float *data = data_write<float>();
        if (data) for_each_element([data](size_t off) { data[off] = 1.0f; });
    } else if (_dtype == DType::kDouble) {
        double *data = data_write<double>();
        if (data) for_each_element([data](size_t off) { data[off] = 1.0; });
    } else if (_dtype == DType::kInt) {
        int32_t *data = data_write<int32_t>();
        if (data) for_each_element([data](size_t off) { data[off] = 1; });
    } else if (_dtype == DType::kLong) {
        int64_t *data = data_write<int64_t>();
        if (data) for_each_element([data](size_t off) { data[off] = 1; });
    } else if (_dtype == DType::kBool) {
        bool *data = data_write<bool>();
        if (data) for_each_element([data](size_t off) { data[off] = true; });
    }
}

/**
 * @brief 随机初始化张量
 * @details 使用C++11线程安全的随机数生成器，生成[0, 1)之间的随机数
 * @note 仅支持float和double类型的张量
 */
void Tensor::rand() {
    size_t count = numel();
    thread_local std::mt19937 generator(std::random_device{}());
    std::uniform_real_distribution<float> distribution_float(0.0f, 1.0f);
    std::uniform_real_distribution<double> distribution_double(0.0, 1.0);

    auto for_each_element = [this, count](auto fn) {
        if (is_contiguous()) {
            for (size_t i = 0; i < count; ++i) fn(i);
        } else {
            RankScratch scratch;
            auto coord = scratch.zeros(_shape.size());
            for (size_t lin = 0; lin < count; ++lin) {
                size_t off = 0;
                for (size_t d = 0; d < coord.size(); ++d) off += coord[d] * _strides[d];
                fn(off);
                for (int d = static_cast<int>(coord.size()) - 1; d >= 0; --d) {
                    if (++coord[d] < _shape[d]) break;
                    coord[d] = 0;
                }
            }
        }
    };

    if (_dtype == DType::kFloat) {
        float *data = data_write<float>();
        if (data) for_each_element([data, &distribution_float](size_t off) { data[off] = distribution_float(generator); });
    } else if (_dtype == DType::kDouble) {
        double *data = data_write<double>();
        if (data) for_each_element([data, &distribution_double](size_t off) { data[off] = distribution_double(generator); });
    }
}

// 矩阵乘法
Tensor Tensor::matmul(const Tensor &other) const {
    CT_AUTO_REGION(op::MatMul, *this, &other);
    // 使用调度器执行矩阵乘法
    Tensor result = AutoGrad::dispatch<op::MatMul>(*this, other);

    return result;
}

// ======================= 缺失方法实现 =======================

// 默认构造函数
Tensor::Tensor()
    : tensor_id_(global_tensor_id++), _storage_offset(0), _device(DeviceType::kCPU),
      _dtype(DType::kFloat) {
    computeStrides();
}

// 触发惰性物化（LazyBox）：由 data_read() 在 storage 为空且带物化闭包时调用。
// 物化结果缓存在物化器内，返回引用保证 data_read() 返回的指针在其存活期间有效。
Tensor &Tensor::materializeLazy_() const {
    return _lazy->materialize();
}

// 检查存储偏移是否有效：必须保证 offset + numel() <= storage.size()
bool Tensor::check_storage_offset() const {
    if (_storage_offset >= _storage.size()) {
        return false;
    }
    const size_t n = numel();
    if (n == 0) {
        return true;
    }
    return (_storage.size() - _storage_offset) >= n;
}

// ReLU激活函数
Tensor Tensor::relu() const {
    CT_AUTO_REGION(op::ReLU, *this);
    // 简单实现ReLU激活函数
    Tensor result = AutoGrad::dispatch<op::ReLU>(*this);

    return result;
}

Tensor &Tensor::relu_() {
    check_inplace_safe_("relu_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::ReLU);
    return *this;
}

// Leaky ReLU激活函数
Tensor Tensor::leaky_relu(float negative_slope) const {
    // 当前 LReLU kernel 固定 negative_slope = 0.01f；传入其他值会静默使用默认值
    (void)negative_slope;
    Tensor result = AutoGrad::dispatch<op::LReLU>(*this);

    return result;
}

Tensor &Tensor::leaky_relu_(float negative_slope) {
    check_inplace_safe_("leaky_relu_");
    // 当前 LReLU kernel 固定 negative_slope = 0.01f；传入其他值会静默使用默认值
    (void)negative_slope;
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::LReLU);
    return *this;
}

Tensor Tensor::dot(const Tensor &other) const {
    Tensor result = AutoGrad::dispatch<op::Dot>(*this, other);

    return result;
}

Tensor Tensor::cos() const {
    Tensor result = AutoGrad::dispatch<op::Cos>(*this);

    return result;
}

Tensor &Tensor::cos_() {
    check_inplace_safe_("cos_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::Cos);
    return *this;
}

Tensor Tensor::sin() const {
    Tensor result = AutoGrad::dispatch<op::Sin>(*this);

    return result;
}

Tensor &Tensor::sin_() {
    check_inplace_safe_("sin_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::Sin);
    return *this;
}

Tensor &Tensor::neg_() {
    check_inplace_safe_("neg_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::Neg);
    return *this;
}

//  ======================= 线性代数专用（2026-08-10）=======================

void Tensor::rot(Tensor& other, float c, float s) {
    // in-place op：要求两向量都不能在 autograd 追踪
    check_inplace_safe_("rot");
    other.check_inplace_safe_("rot");
    CtorchScheduler::getInstance().dispatch_rot(*this, other, c, s);
}

void Tensor::applyHouseholder(const Tensor& v, float tau, std::size_t k_offset) {
    check_inplace_safe_("applyHouseholder");
    // 默认 p_cols = self.shape()[1]
    const std::size_t p_cols = (this->shape().size() == 2) ? this->shape()[1] : 0;
    CtorchScheduler::getInstance().dispatch_applyhk(*this, v, tau, k_offset, p_cols);
}

namespace {
bool stableCPU(const Tensor& x) {
    return x.device()==DeviceType::kCPU &&
           (x.dtype()==DType::kFloat || x.dtype()==DType::kDouble);
}
void reduceDenseCPU(const Tensor& src, size_t outer, size_t length, size_t inner,
                    Tensor& dst, bool mean) {
    if (!outer || !inner) return;
    if (!length) {
        dst.zero();
        return;
    }
    if (src.dtype()==DType::kFloat)
        ctorch::kernels::cpu::reduce(src.data_read<float>(),outer,length,inner,dst.data_write<float>(),mean);
    else
        ctorch::kernels::cpu::reduce(src.data_read<double>(),outer,length,inner,dst.data_write<double>(),mean);
}
} // namespace

Tensor Tensor::sum() const {
    if ((!_lazy && _storage.empty()) || numel()==0) {
        Tensor result(ShapeTag{}, {1}, _dtype, _device);
        if (_dtype == DType::kFloat) {
            float* rw = result.data_write<float>();
            if (rw) *rw = 0.0f;
        }
        return result;
    }
    if (_shape.empty()) {
        Tensor result = *this;
        if (AutoGrad::EnableGrad && requires_grad()) {
            auto result_ptr = std::make_shared<Tensor>(result);
            result_ptr->set_requires_grad(true);
            result.set_requires_grad(true);
            std::weak_ptr<Tensor> result_weak = result_ptr;
            AutoGrad::registerNode<SumNode>(*this, result_weak);
            if (result_ptr->getRelatedNode()) {
                result.setRelatedNode(result_ptr->getRelatedNode());
                result_ptr->getRelatedNode()->setResultOwner(result_ptr);
            }
        }
        return result;
    }
    const size_t N = numel();
    std::optional<Tensor> materialized;
    if (!is_contiguous()) materialized.emplace(contiguousRaw());
    const Tensor& src = materialized ? *materialized : *this;
    Tensor result = [&] {
        if (stableCPU(src)) {
            Tensor out(ShapeTag{}, {}, _dtype, _device, false);
            reduceDenseCPU(src,1,N,1,out,false);
            return out;
        }
        Tensor flat=src.reshapeNoGrad({N});
        flat.detach_autograd();
        flat.set_requires_grad(false);
        Tensor ones(ShapeTag{}, ctorch::TensorAxis{N}, _dtype, _device);
        ones.ones();
        return flat.dot(ones);
    }();

    if (AutoGrad::EnableGrad && requires_grad()) {
        auto result_ptr = std::make_shared<Tensor>(result);
        result_ptr->set_requires_grad(true);
        result.set_requires_grad(true);
        std::weak_ptr<Tensor> result_weak = result_ptr;
        AutoGrad::registerNode<SumNode>(*this, result_weak);
        if (result_ptr->getRelatedNode()) {
            result.setRelatedNode(result_ptr->getRelatedNode());
            result_ptr->getRelatedNode()->setResultOwner(result_ptr);
        }
    }
    return result;
}

// ======================= 运算符模板辅助函数 =======================

// 二元 Tensor-Tensor 运算模板 (+, -, *, /)
template <op OpType,bool OwnedScalar=false> static Tensor binaryOpImpl(const Tensor &a, const Tensor &b) {
    if (a.dtype() != b.dtype()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                    "张量数据类型不匹配");
    }
    if (a.device() != b.device()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DEVICE_COMPAT,
                                    "张量设备类型不匹配");
    }
    if constexpr(OpType==op::Mul || OpType==op::Add) {
#if defined(CT_ENABLE_MLIR) && !defined(CT_DISABLE_C3)
        if(ct::c3::automatic::cheapBinary(a,b)) {
            ct::c3::automatic::Scope guard;
            return AutoGrad::dispatch<OpType>(a,b);
        }
#endif
        CT_AUTO_REGION(OpType,a,&b,OwnedScalar);
    }
    return AutoGrad::dispatch<OpType>(a, b);
}

// 标量运算模板 (Tensor op float)
template <typename OpFunc>
static Tensor scalarOpImpl(const Tensor &self, float scalar, OpFunc &&op_func) {
    Tensor result(self);
    result.storage() = self.storage().clone();
    size_t count     = self.numel();
    switch (self.dtype()) {
    case DType::kFloat: {
        float *data = result.data_write<float>();
        for (size_t i = 0; i < count; ++i)
            op_func(data[i], scalar);
        break;
    }
    case DType::kDouble: {
        double *data = result.data_write<double>();
        for (size_t i = 0; i < count; ++i)
            op_func(data[i], static_cast<double>(scalar));
        break;
    }
    case DType::kInt: {
        int32_t *data = result.data_write<int32_t>();
        for (size_t i = 0; i < count; ++i)
            op_func(data[i], static_cast<int32_t>(scalar));
        break;
    }
    case DType::kLong: {
        int64_t *data = result.data_write<int64_t>();
        for (size_t i = 0; i < count; ++i)
            op_func(data[i], static_cast<int64_t>(scalar));
        break;
    }
    default:
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                    "标量运算不支持的dtype");
    }
    return result;
}

// 比较运算模板: Tensor vs 标量
template <typename CmpFunc>
static Tensor cmpScalarOpImpl(const Tensor &self, float scalar, CmpFunc &&cmp) {
    const Tensor self_contig = self.is_contiguous() ? self : self.contiguous();
    Tensor result(ShapeTag{}, self_contig.shape(), DType::kFloat, self_contig.device());
    if (self_contig.dtype() == DType::kFloat) {
        size_t count       = self_contig.numel();
        const float *data  = self_contig.data_read<float>();
        float *result_data = result.data_write<float>();
        for (size_t i = 0; i < count; ++i)
            result_data[i] = cmp(data[i], scalar) ? 1.0f : 0.0f;
    }
    return result;
}

// 比较运算模板: Tensor vs Tensor
template <typename CmpFunc>
static Tensor cmpTensorOpImpl(const Tensor &self, const Tensor &other, CmpFunc &&cmp) {
    if (self.shape() != other.shape()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "张量形状不匹配");
    }
    if (self.dtype() != other.dtype()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                    "张量数据类型不匹配");
    }
    const Tensor self_contig = self.is_contiguous() ? self : self.contiguous();
    const Tensor other_contig = other.is_contiguous() ? other : other.contiguous();
    Tensor result(ShapeTag{}, self_contig.shape(), DType::kFloat, self_contig.device());
    if (self_contig.dtype() == DType::kFloat) {
        size_t count            = self_contig.numel();
        const float *data       = self_contig.data_read<float>();
        const float *other_data = other_contig.data_read<float>();
        float *result_data      = result.data_write<float>();
        for (size_t i = 0; i < count; ++i)
            result_data[i] = cmp(data[i], other_data[i]) ? 1.0f : 0.0f;
    }
    return result;
}

// 比较运算模板: 标量 vs Tensor (自由函数用)
template <typename CmpFunc>
static Tensor cmpScalarTensorOpImpl(float scalar, const Tensor &tensor, CmpFunc &&cmp) {
    const Tensor tensor_contig = tensor.is_contiguous() ? tensor : tensor.contiguous();
    Tensor result(ShapeTag{}, tensor_contig.shape(), DType::kFloat, tensor_contig.device());
    if (tensor_contig.dtype() == DType::kFloat) {
        size_t count       = tensor_contig.numel();
        const float *data  = tensor_contig.data_read<float>();
        float *result_data = result.data_write<float>();
        for (size_t i = 0; i < count; ++i)
            result_data[i] = cmp(scalar, data[i]) ? 1.0f : 0.0f;
    }
    return result;
}

// ======================= 二元 Tensor-Tensor 运算符 (+, -, *, /) =======================

Tensor Tensor::operator/(const Tensor &other) const { return binaryOpImpl<op::Div>(*this, other); }
Tensor Tensor::operator-(const Tensor &other) const { return binaryOpImpl<op::Sub>(*this, other); }
Tensor Tensor::operator*(const Tensor &other) const { return binaryOpImpl<op::Mul>(*this, other); }

// ======================= 标量运算符 (Tensor op float) =======================

Tensor Tensor::operator*(float scalar) const {
    Tensor scalar_tensor(scalar, _device);
    if (_dtype!=DType::kFloat) scalar_tensor=scalar_tensor.to(_dtype);
    return binaryOpImpl<op::Mul,true>(*this,scalar_tensor);
}

// 一元负号运算符
Tensor Tensor::operator-() const { return AutoGrad::dispatch<op::Neg>(*this); }

// 张量加法运算符
Tensor Tensor::operator+(const Tensor &other) const { return binaryOpImpl<op::Add>(*this, other); }

Tensor Tensor::operator+(float scalar) const {
    Tensor scalar_tensor(scalar, _device);
    if (_dtype!=DType::kFloat) scalar_tensor=scalar_tensor.to(_dtype);
    return binaryOpImpl<op::Add,true>(*this,scalar_tensor);
}

Tensor Tensor::operator-(float scalar) const {
    Tensor scalar_tensor(scalar, _device);
    scalar_tensor = scalar_tensor.to(_dtype);
    return binaryOpImpl<op::Sub>(*this, scalar_tensor);
}

Tensor Tensor::operator/(float scalar) const {
    if (std::abs(scalar) < std::numeric_limits<float>::epsilon()) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::TENSOR_STATE,
                                    "除零错误：标量除法中除数为零");
    }
    // [Fix 2026-09-16] 与 operator+ / - / * 的标量版本保持一致，改走
    // binaryOpImpl -> AutoGrad::dispatch。旧实现走 scalarOpImpl（copy-and-mutate，
    // 不注册 grad_fn），导致 x / 标量 的反向传播静默失效：结果张量因拷贝构造
    // 继承了源张量的 autograd 元数据，看起来 requires_grad=true 且有 node，
    // 但实际上没有 DivNode 挂接，梯度恒为零且不报错。
    Tensor scalar_tensor(scalar, _device);
    scalar_tensor = scalar_tensor.to(_dtype);
    return binaryOpImpl<op::Div>(*this, scalar_tensor);
}

// ======================= 比较操作符实现 =======================

// Tensor vs 标量
Tensor Tensor::operator>(float scalar) const {
    return cmpScalarOpImpl(*this, scalar, std::greater<>{});
}
Tensor Tensor::operator<(float scalar) const {
    return cmpScalarOpImpl(*this, scalar, std::less<>{});
}
Tensor Tensor::operator==(float scalar) const {
    return cmpScalarOpImpl(*this, scalar, std::equal_to<>{});
}
Tensor Tensor::operator>=(float scalar) const {
    return cmpScalarOpImpl(*this, scalar, std::greater_equal<>{});
}
Tensor Tensor::operator<=(float scalar) const {
    return cmpScalarOpImpl(*this, scalar, std::less_equal<>{});
}
Tensor Tensor::operator!=(float scalar) const {
    return cmpScalarOpImpl(*this, scalar, std::not_equal_to<>{});
}

// Tensor vs Tensor
Tensor Tensor::operator>(const Tensor &other) const {
    return cmpTensorOpImpl(*this, other, std::greater<>{});
}
Tensor Tensor::operator<(const Tensor &other) const {
    return cmpTensorOpImpl(*this, other, std::less<>{});
}
Tensor Tensor::operator==(const Tensor &other) const {
    return cmpTensorOpImpl(*this, other, std::equal_to<>{});
}
Tensor Tensor::operator>=(const Tensor &other) const {
    return cmpTensorOpImpl(*this, other, std::greater_equal<>{});
}
Tensor Tensor::operator<=(const Tensor &other) const {
    return cmpTensorOpImpl(*this, other, std::less_equal<>{});
}
Tensor Tensor::operator!=(const Tensor &other) const {
    return cmpTensorOpImpl(*this, other, std::not_equal_to<>{});
}

// ======================= 辅助方法 =======================

// 检查索引是否在边界内
bool Tensor::check_index_bounds(const std::vector<size_t> &indices) const {
    if (indices.size() != _shape.size()) {
        return false;
    }
    for (size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= _shape[i]) {
            return false;
        }
    }
    return true;
}

// ======================= 全局函数实现 =======================

// 全局的matMul函数
Tensor matMul(const Tensor &a, const Tensor &b) { return AutoGrad::dispatch<op::MatMul>(a, b); }

// 计算两个张量的广播结果
BroadCastResult broadCast(const Tensor &a, const Tensor &tensor2) {
    // 简化实现，返回默认的广播结果
    BroadCastResult result;
    result.logicShape    = a.shape();
    result.logicStridesA = a.strides();
    result.logicStridesB = tensor2.strides();
    return result;
}

/**
 * @brief 标量加法操作符重载（右操作数）
 * @details 实现标量与张量的加法操作
 * @param scalar 标量值
 * @param tensor 张量
 * @return 加法结果张量
 */
Tensor operator+(float scalar, const Tensor &tensor) { return tensor + scalar; }

/**
 * @brief 标量减法操作符重载（右操作数）
 * @details 实现标量与张量的减法操作
 * @param scalar 标量值
 * @param tensor 张量
 * @return 减法结果张量
 */
Tensor operator-(float scalar, const Tensor &tensor) {
    Tensor scalar_tensor(scalar, tensor.device());
    scalar_tensor = scalar_tensor.to(tensor.dtype());
    return scalar_tensor - tensor;
}

/**
 * @brief 标量乘法操作符重载（右操作数）
 * @details 实现标量与张量的乘法操作
 * @param scalar 标量值
 * @param tensor 张量
 * @return 乘法结果张量
 */
Tensor operator*(float scalar, const Tensor &tensor) { return tensor * scalar; }

/**
 * @brief 标量除法操作符重载（右操作数）
 * @details 实现标量与张量的除法操作
 * @param scalar 标量值
 * @param tensor 张量
 * @return 除法结果张量
 */
Tensor operator/(float scalar, const Tensor &tensor) {
    Tensor scalar_tensor(scalar, tensor.device());
    scalar_tensor = scalar_tensor.to(tensor.dtype());
    return scalar_tensor / tensor;
}

// ======================= 比较操作符重载（标量 vs 张量，右操作数） =======================

Tensor operator>(float scalar, const Tensor &tensor) {
    return cmpScalarTensorOpImpl(scalar, tensor, std::greater<>{});
}
Tensor operator<(float scalar, const Tensor &tensor) {
    return cmpScalarTensorOpImpl(scalar, tensor, std::less<>{});
}
Tensor operator==(float scalar, const Tensor &tensor) {
    return cmpScalarTensorOpImpl(scalar, tensor, std::equal_to<>{});
}
Tensor operator>=(float scalar, const Tensor &tensor) {
    return cmpScalarTensorOpImpl(scalar, tensor, std::greater_equal<>{});
}
Tensor operator<=(float scalar, const Tensor &tensor) {
    return cmpScalarTensorOpImpl(scalar, tensor, std::less_equal<>{});
}
Tensor operator!=(float scalar, const Tensor &tensor) {
    return cmpScalarTensorOpImpl(scalar, tensor, std::not_equal_to<>{});
}

// 输出张量信息
std::ostream &operator<<(std::ostream &os, const Tensor &tensor) {
    os << "Tensor(shape=[";
    for (size_t i = 0; i < tensor.shape().size(); ++i) {
        if (i > 0)
            os << ", ";
        os << tensor.shape()[i];
    }
    os << "], dtype=" << dtypeToString(tensor.dtype()) << ")";
    return os;
}

// 显式实例化checkDType模板函数
template void Tensor::checkDType<float>() const;
template void Tensor::checkDType<double>() const;
template void Tensor::checkDType<int32_t>() const;
template void Tensor::checkDType<int64_t>() const;

// Tanh激活函数
Tensor Tensor::tanh() const {
    CT_AUTO_REGION(op::Tanh, *this);
    Tensor result = AutoGrad::dispatch<op::Tanh>(*this);

    return result;
}

Tensor &Tensor::tanh_() {
    check_inplace_safe_("tanh_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::Tanh);
    return *this;
}

// Sigmoid激活函数
Tensor Tensor::sigmoid() const {
    Tensor result = AutoGrad::dispatch<op::Sigmoid>(*this);

    return result;
}

Tensor &Tensor::sigmoid_() {
    check_inplace_safe_("sigmoid_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::Sigmoid);
    return *this;
}

// GELU激活函数
Tensor Tensor::gelu() const {
    Tensor result = AutoGrad::dispatch<op::GELU>(*this);

    return result;
}

Tensor &Tensor::gelu_() {
    check_inplace_safe_("gelu_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::GELU);
    return *this;
}

// SiLU激活函数 (PEL25 §6 SwiGLU 算子开发协议 Stage 5.1)
//
// Stage 5.1 简化: 改走 AutoGrad::dispatch<op::SiLU>(*this) 模板, 跟 gelu() 模式一致
//   - C3 dispatch 自动选最优 kernel (kSIMD > kCPU > kAMX)
//   - SiLUNode 由 dispatch 模板 if constexpr 分支自动注册
//   - Stage 4 真 SIMD (ct::kernels::simd::silu256_ps) 路径在用户代码激活
Tensor Tensor::silu() const {
    return AutoGrad::dispatch<op::SiLU>(*this);
}

// SwiGLU激活函数 (PEL25 §6 SwiGLU 算子开发协议 Stage 5.1, 双输入)
//
// Stage 5.1 简化: 改走 AutoGrad::dispatch<op::SwiGLU>(*this, gate) 模板
//   - C3 dispatch 走 set_bin 表, 优先 SwiGLU_SIMD_kernel (Stage 4 真 SIMD)
//   - SwiGLUNode 由 dispatch 模板 if constexpr 分支自动注册 (双输入)
Tensor Tensor::swiglu(const Tensor& gate) const {
    return AutoGrad::dispatch<op::SwiGLU>(*this, gate);
}

// Softmax激活函数
Tensor Tensor::softmax(int dim) const { return AutoGrad::dispatch_softmax(*this, dim); }

// Max操作
Tensor Tensor::max() const {
    Tensor result(ShapeTag{}, {}, _dtype, _device);
    const Tensor src = is_contiguous() ? *this : contiguousRaw();

    if (_dtype == DType::kFloat) {
        const float *data = src.data_read<float>();
        if (!data || src.numel() == 0) {
            return result;
        }
        float max_val = data[0];
        for (size_t i = 1; i < src.numel(); ++i) {
            if (data[i] > max_val) {
                max_val = data[i];
            }
        }
        result._storage    = Storage(1, _dtype, _device);
        float *result_data = result.data_write<float>();
        if (result_data) {
            *result_data = max_val;
        }
    } else if (_dtype == DType::kDouble) {
        const double *data = src.data_read<double>();
        if (!data || src.numel() == 0) {
            return result;
        }
        double max_val = data[0];
        for (size_t i = 1; i < src.numel(); ++i) {
            if (data[i] > max_val) {
                max_val = data[i];
            }
        }
        result._storage    = Storage(1, _dtype, _device);
        double *result_data = result.data_write<double>();
        if (result_data) {
            *result_data = max_val;
        }
    }

    return result;
}

Tensor Tensor::max(int dim, bool keepdim) const {
    if (dim < 0) dim += static_cast<int>(_shape.size());
    if (dim < 0 || dim >= static_cast<int>(_shape.size())) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION, "维度超出范围");
    }
    const Tensor src = is_contiguous() ? *this : contiguousRaw();
    std::vector<size_t> output_shape;
    output_shape.reserve(src._shape.size());
    for (size_t i = 0; i < src._shape.size(); ++i) {
        if (i == static_cast<size_t>(dim)) {
            if (keepdim) output_shape.push_back(1);
        } else {
            output_shape.push_back(src._shape[i]);
        }
    }
    if (output_shape.empty()) output_shape = {1};
    Tensor result(ShapeTag{}, output_shape, _dtype, _device);
    const size_t dim_size = src._shape[dim];
    size_t pre_dim_elements = 1;
    for (int i = 0; i < dim; ++i) pre_dim_elements *= src._shape[i];
    size_t post_dim_elements = 1;
    for (size_t i = dim + 1; i < src._shape.size(); ++i) post_dim_elements *= src._shape[i];
    const size_t stride_dim = post_dim_elements;
    const size_t pre_dim_stride = dim_size * post_dim_elements;

    if (_dtype == DType::kFloat) {
        const float *data = src.data_read<float>();
        float *result_data = result.data_write<float>();
        if (data && result_data) {
            for (size_t i = 0; i < pre_dim_elements; ++i) {
                for (size_t k = 0; k < post_dim_elements; ++k) {
                    float m = data[i * pre_dim_stride + k];
                    for (size_t j = 1; j < dim_size; ++j) {
                        float v = data[i * pre_dim_stride + j * stride_dim + k];
                        if (v > m) m = v;
                    }
                    result_data[i * post_dim_elements + k] = m;
                }
            }
        }
    } else if (_dtype == DType::kDouble) {
        const double *data = src.data_read<double>();
        double *result_data = result.data_write<double>();
        if (data && result_data) {
            for (size_t i = 0; i < pre_dim_elements; ++i) {
                for (size_t k = 0; k < post_dim_elements; ++k) {
                    double m = data[i * pre_dim_stride + k];
                    for (size_t j = 1; j < dim_size; ++j) {
                        double v = data[i * pre_dim_stride + j * stride_dim + k];
                        if (v > m) m = v;
                    }
                    result_data[i * post_dim_elements + k] = m;
                }
            }
        }
    } else {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE, "max(dim): 不支持的数据类型");
    }
    return result;
}

Tensor Tensor::max(const std::vector<int> &dims, bool keepdim) const {
    if (dims.empty()) return max();
    std::vector<int> sorted_dims = dims;
    std::sort(sorted_dims.begin(), sorted_dims.end(), std::greater<int>());
    Tensor result = max(sorted_dims[0], keepdim);
    for (size_t i = 1; i < sorted_dims.size(); ++i) {
        result = result.max(sorted_dims[i], keepdim);
    }
    return result;
}

// Min操作
Tensor Tensor::min() const {
    Tensor result(ShapeTag{}, {}, _dtype, _device);
    const Tensor src = is_contiguous() ? *this : contiguousRaw();

    if (_dtype == DType::kFloat) {
        const float *data = src.data_read<float>();
        if (!data || src.numel() == 0) {
            return result;
        }
        float min_val = data[0];
        for (size_t i = 1; i < src.numel(); ++i) {
            if (data[i] < min_val) {
                min_val = data[i];
            }
        }
        result._storage    = Storage(1, _dtype, _device);
        float *result_data = result.data_write<float>();
        if (result_data) {
            *result_data = min_val;
        }
    } else if (_dtype == DType::kDouble) {
        const double *data = src.data_read<double>();
        if (!data || src.numel() == 0) {
            return result;
        }
        double min_val = data[0];
        for (size_t i = 1; i < src.numel(); ++i) {
            if (data[i] < min_val) {
                min_val = data[i];
            }
        }
        result._storage    = Storage(1, _dtype, _device);
        double *result_data = result.data_write<double>();
        if (result_data) {
            *result_data = min_val;
        }
    }

    return result;
}

Tensor Tensor::min(int dim, bool keepdim) const {
    if (dim < 0) dim += static_cast<int>(_shape.size());
    if (dim < 0 || dim >= static_cast<int>(_shape.size())) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION, "维度超出范围");
    }
    const Tensor src = is_contiguous() ? *this : contiguousRaw();
    std::vector<size_t> output_shape;
    output_shape.reserve(src._shape.size());
    for (size_t i = 0; i < src._shape.size(); ++i) {
        if (i == static_cast<size_t>(dim)) {
            if (keepdim) output_shape.push_back(1);
        } else {
            output_shape.push_back(src._shape[i]);
        }
    }
    if (output_shape.empty()) output_shape = {1};
    Tensor result(ShapeTag{}, output_shape, _dtype, _device);
    const size_t dim_size = src._shape[dim];
    size_t pre_dim_elements = 1;
    for (int i = 0; i < dim; ++i) pre_dim_elements *= src._shape[i];
    size_t post_dim_elements = 1;
    for (size_t i = dim + 1; i < src._shape.size(); ++i) post_dim_elements *= src._shape[i];
    const size_t stride_dim = post_dim_elements;
    const size_t pre_dim_stride = dim_size * post_dim_elements;

    if (_dtype == DType::kFloat) {
        const float *data = src.data_read<float>();
        float *result_data = result.data_write<float>();
        if (data && result_data) {
            for (size_t i = 0; i < pre_dim_elements; ++i) {
                for (size_t k = 0; k < post_dim_elements; ++k) {
                    float m = data[i * pre_dim_stride + k];
                    for (size_t j = 1; j < dim_size; ++j) {
                        float v = data[i * pre_dim_stride + j * stride_dim + k];
                        if (v < m) m = v;
                    }
                    result_data[i * post_dim_elements + k] = m;
                }
            }
        }
    } else if (_dtype == DType::kDouble) {
        const double *data = src.data_read<double>();
        double *result_data = result.data_write<double>();
        if (data && result_data) {
            for (size_t i = 0; i < pre_dim_elements; ++i) {
                for (size_t k = 0; k < post_dim_elements; ++k) {
                    double m = data[i * pre_dim_stride + k];
                    for (size_t j = 1; j < dim_size; ++j) {
                        double v = data[i * pre_dim_stride + j * stride_dim + k];
                        if (v < m) m = v;
                    }
                    result_data[i * post_dim_elements + k] = m;
                }
            }
        }
    } else {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE, "min(dim): 不支持的数据类型");
    }
    return result;
}

Tensor Tensor::min(const std::vector<int> &dims, bool keepdim) const {
    if (dims.empty()) return min();
    std::vector<int> sorted_dims = dims;
    std::sort(sorted_dims.begin(), sorted_dims.end(), std::greater<int>());
    Tensor result = min(sorted_dims[0], keepdim);
    for (size_t i = 1; i < sorted_dims.size(); ++i) {
        result = result.min(sorted_dims[i], keepdim);
    }
    return result;
}

// Square操作
Tensor Tensor::square() const {
    Tensor result = *this * *this;

    return result;
}

// MSE损失函数
Tensor Tensor::mse_loss(const Tensor &target) const {
    Tensor result = AutoGrad::dispatch<op::MSE>(*this, target);

    return result;
}

// CrossEntropy损失函数
Tensor Tensor::cross_entropy(const Tensor &target) const {
    Tensor result = AutoGrad::dispatch<op::CE>(*this, target);

    return result;
}

// MAE损失函数
Tensor Tensor::mae_loss(const Tensor &target) const {
    Tensor result = AutoGrad::dispatch<op::MAE>(*this, target);

    return result;
}

std::shared_ptr<Node> Tensor::getRelatedNode() {
    return static_cast<const Tensor&>(*this).getRelatedNode();
}
std::shared_ptr<Node> Tensor::getRelatedNode() const {
    auto& slot = _autograd_meta._node;
    if (!_autograd_meta._deferred_leaf) return slot;
    if (auto old = std::atomic_load(&slot)) return old;
    auto fresh = createGradAccumulator(autogradSelf());
    std::shared_ptr<Node> expected;
    if (std::atomic_compare_exchange_strong(&slot, &expected, fresh)) return fresh;
    return expected;
}
void Tensor::setRelatedNode(std::shared_ptr<Node> ptr) const {
    _autograd_meta._deferred_leaf = false;
    _autograd_meta._node = std::move(ptr);
}
void Tensor::setGrad(std::shared_ptr<Tensor> grad) { _autograd_meta._grad = std::move(grad); }
// 求张量的和
Tensor Tensor::sum(int dim, bool keepdim) const {
    if(dim==1 && keepdim) { CT_AUTO_REGION(op::Sum,*this); }
    if (dim < 0) {
        dim += _shape.size();
    }
    if (dim < 0 || dim >= static_cast<int>(_shape.size())) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "sum: 维度超出范围");
    }

    // [R1 Memory Safety Fix]: 物化非连续视图, 杜绝越界读取与零填充错乱
    std::optional<Tensor> materialized;
    if (!is_contiguous()) materialized.emplace(contiguousRaw());
    const Tensor& src = materialized ? *materialized : *this;

    std::vector<size_t> output_shape;
    output_shape.reserve(src._shape.size());
    for (size_t i = 0; i < src._shape.size(); ++i) {
        if (i == static_cast<size_t>(dim)) {
            if (keepdim) {
                output_shape.push_back(1);
            }
        } else {
            output_shape.push_back(src._shape[i]);
        }
    }

    if (output_shape.empty()) {
        output_shape = {1};
    }

    Tensor result(ShapeTag{}, output_shape, _dtype, _device, !stableCPU(src));

#ifdef __APPLE__
    if (_device == DeviceType::kMPS) {
        MPS_flush_wait(true);
    }
#endif

    const size_t dim_size = src._shape[dim];
    size_t pre_dim_elements = 1;
    for (int i = 0; i < dim; ++i) {
        pre_dim_elements *= src._shape[i];
    }

    size_t post_dim_elements = 1;
    for (size_t i = dim + 1; i < src._shape.size(); ++i) {
        post_dim_elements *= src._shape[i];
    }

    // 在连续张量中, dim 维步长恒为 post_dim_elements, 外部步长恒为 dim_size * post_dim_elements
    const size_t stride_dim = post_dim_elements;
    const size_t pre_dim_stride = dim_size * post_dim_elements;

    if (stableCPU(src)) {
        reduceDenseCPU(src,pre_dim_elements,dim_size,post_dim_elements,result,false);
    } else switch (_dtype) {
    case DType::kFloat: {
        const float *data  = src.data_read<float>();
        float *result_data = result.data_write<float>();
        // 仅当最内维归约(post_dim_elements == 1)时, 每行 dim_size 个元素才是连续的
        if (post_dim_elements == 1) {
            ctorch::kernels::simd::reduce_rows_sum_f32(data, pre_dim_elements, dim_size, result_data);
        } else {
            for (size_t i = 0; i < pre_dim_elements; ++i) {
                for (size_t k = 0; k < post_dim_elements; ++k) {
                    float sum = 0.0f;
                    for (size_t j = 0; j < dim_size; ++j) {
                        size_t index = i * pre_dim_stride + j * stride_dim + k;
                        sum += data[index];
                    }
                    result_data[i * post_dim_elements + k] = sum;
                }
            }
        }
        break;
    }
    case DType::kDouble: {
        const double *data  = src.data_read<double>();
        double *result_data = result.data_write<double>();
        for (size_t i = 0; i < pre_dim_elements; ++i) {
            for (size_t k = 0; k < post_dim_elements; ++k) {
                double sum = 0.0;
                for (size_t j = 0; j < dim_size; ++j) {
                    size_t index = i * pre_dim_stride + j * stride_dim + k;
                    sum += data[index];
                }
                result_data[i * post_dim_elements + k] = sum;
            }
        }
        break;
    }
    default:
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                    "sum: 不支持的数据类型");
    }

    // 反向传播: 节点连接到 *this (保留图拓扑), 但记录正确的连续归约步长
    if (AutoGrad::EnableGrad && requires_grad()) {
        auto result_ptr = std::make_shared<Tensor>(result);
        result_ptr->set_requires_grad(true);
        result.set_requires_grad(true);
        std::weak_ptr<Tensor> result_weak = result_ptr;
        AutoGrad::registerNode<DimReduceNode>(*this, result_weak);
        auto related = result_ptr->getRelatedNode();
        if (related) {
            result.setRelatedNode(related);
            auto node = std::dynamic_pointer_cast<DimReduceNode>(related);
            if (node) {
                node->setReduceMeta(static_cast<int>(dim), keepdim, dim_size, stride_dim,
                                    pre_dim_elements, post_dim_elements, pre_dim_stride, 1.0f);
            }
            related->setResultOwner(result_ptr);
        }
    }

    return result;
}

namespace {
// Reduce a group in one operation. Sequentially narrowing each intermediate
// can lose the entire residual across two reduced dimensions.
Tensor reduceAxes(const Tensor& x,const std::vector<int>& dims,bool keep,bool mean) {
    if (dims.empty()) return mean?x.mean():x.sum();
    if (dims.size()==1) return mean?x.mean(dims.front(),keep):x.sum(dims.front(),keep);

    const int rank=static_cast<int>(x.dim());
    std::vector<int> axes=dims;
    for (auto& a:axes) {
        if (a<0) a+=rank;
        if (a<0 || a>=rank)
            CtorchError::throwException(ErrorPlatform::kGENERAL,ErrorType::DIMENSION,
                                        "reduction axis out of range");
    }
    std::sort(axes.begin(),axes.end());
    if (std::adjacent_find(axes.begin(),axes.end())!=axes.end())
        CtorchError::throwException(ErrorPlatform::kGENERAL,ErrorType::DIMENSION,
                                    "duplicate reduction axis");
    if (!stableCPU(x) || !x.numel()) {
        auto one=[&](const Tensor& t,int a){ return mean?t.mean(a,keep):t.sum(a,keep); };
        Tensor result=one(x,axes.back());
        for (size_t i=axes.size()-1;i--;) result=one(result,axes[i]);
        return result;
    }
    std::vector<size_t> out;
    std::vector<int> kept;
    size_t width=1;
    for (int a=0;a<rank;++a) {
        if (std::binary_search(axes.begin(),axes.end(),a)) {
            width*=x.sizes()[a];
            if (keep) out.push_back(1);
        } else {
            kept.push_back(a);
            out.push_back(x.sizes()[a]);
        }
    }
    if (kept.empty()) {
        if (out.empty()) out.push_back(1);
        return (mean?x.mean():x.sum()).reshape(out);
    }
    size_t inner=1;
    std::optional<Tensor> view;
    if (axes.back()-axes.front()+1==static_cast<int>(axes.size())) {
        for (int a=axes.back()+1;a<rank;++a) inner*=x.sizes()[a];
    } else {
        // Bring retained axes to the front in their original order using
        // differentiable views. Only the final layout may need a dense copy.
        std::vector<int> order(rank);
        for (int a=0;a<rank;++a) order[a]=a;
        for (size_t j=0;j<kept.size();++j) {
            auto k=std::find(order.begin()+j,order.end(),kept[j])-order.begin();
            if (k==static_cast<int>(j)) continue;
            auto next=(view?*view:x).transpose(int(j),int(k));
            view.emplace(std::move(next));
            std::swap(order[j],order[k]);
        }
    }
    const Tensor& src=view?*view:x;
    const auto outer=src.numel()/width/inner;
    auto group=[&](const Tensor& t){return t.reshape({outer,width,inner});};
    auto grouped=src.is_contiguous()?group(src):group(src.contiguous());
    return (mean?grouped.mean(1,false):grouped.sum(1,false)).reshape(out);
}
} // namespace
Tensor Tensor::sum(const std::vector<int> &dims, bool keepdim) const {
    return reduceAxes(*this,dims,keepdim,false);
}

Tensor Tensor::log() const { return AutoGrad::dispatch<op::Log>(*this); }

Tensor &Tensor::log_() {
    check_inplace_safe_("log_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::Log);
    return *this;
}

Tensor Tensor::exp() const { return AutoGrad::dispatch<op::Exp>(*this); }

// 2026/9/17: 补上实现。此前 Tensor.h 只声明了 sqrt() 而没有定义（悬空声明）。
Tensor Tensor::sqrt() const { return AutoGrad::dispatch<op::Sqrt>(*this); }

Tensor &Tensor::exp_() {
    check_inplace_safe_("exp_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::Exp);
    return *this;
}

Tensor Tensor::abs() const { return AutoGrad::dispatch<op::Abs>(*this); }

Tensor &Tensor::abs_() {
    check_inplace_safe_("abs_");
    CtorchScheduler::getInstance().dispatch_inplace(*this, op::Abs);
    return *this;
}

Tensor Tensor::min(const Tensor &other) const { return AutoGrad::dispatch<op::Min>(*this, other); }

Tensor Tensor::max(const Tensor &other) const { return AutoGrad::dispatch<op::Max>(*this, other); }

Tensor Tensor::mean() const {
    if ((!_lazy && _storage.empty()) || numel()==0) {
        Tensor result(ShapeTag{}, {1}, _dtype, _device);
        if (_dtype == DType::kFloat) {
            float* rw = result.data_write<float>();
            if (rw) *rw = 0.0f;
        }
        return result;
    }
    if (_shape.empty()) {
        Tensor result = *this;
        if (AutoGrad::EnableGrad && requires_grad()) {
            auto result_ptr = std::make_shared<Tensor>(result);
            result_ptr->set_requires_grad(true);
            result.set_requires_grad(true);
            std::weak_ptr<Tensor> result_weak = result_ptr;
            AutoGrad::registerNode<MeanNode>(*this, result_weak);
            if (result_ptr->getRelatedNode()) {
                result.setRelatedNode(result_ptr->getRelatedNode());
                result_ptr->getRelatedNode()->setResultOwner(result_ptr);
            }
        }
        return result;
    }
    const size_t N = numel();
    std::optional<Tensor> materialized;
    if (!is_contiguous()) materialized.emplace(contiguousRaw());
    const Tensor& src = materialized ? *materialized : *this;
    Tensor result = [&] {
        if (stableCPU(src)) {
            Tensor out(ShapeTag{}, {}, _dtype, _device, false);
            reduceDenseCPU(src,1,N,1,out,true);
            return out;
        }
        Tensor flat=src.reshapeNoGrad({N});
        flat.detach_autograd();
        flat.set_requires_grad(false);
        Tensor ones(ShapeTag{}, ctorch::TensorAxis{N}, _dtype, _device);
        ones.ones();
        return flat.dot(ones)*(1.0f/static_cast<float>(N));
    }();

    if (AutoGrad::EnableGrad && requires_grad()) {
        auto result_ptr = std::make_shared<Tensor>(result);
        result_ptr->set_requires_grad(true);
        result.set_requires_grad(true);
        std::weak_ptr<Tensor> result_weak = result_ptr;
        AutoGrad::registerNode<MeanNode>(*this, result_weak);
        if (result_ptr->getRelatedNode()) {
            result.setRelatedNode(result_ptr->getRelatedNode());
            result_ptr->getRelatedNode()->setResultOwner(result_ptr);
        }
    }
    return result;
}

Tensor Tensor::mean(int dim, bool keepdim) const {
    if (dim < 0) {
        dim += static_cast<int>(_shape.size());
    }
    if (dim < 0 || dim >= static_cast<int>(_shape.size())) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DIMENSION,
                                    "mean: 维度超出范围");
    }

    // [R1 Memory Safety Fix]: 物化非连续视图, 杜绝越界读取与零填充错乱
    std::optional<Tensor> materialized;
    if (!is_contiguous()) materialized.emplace(contiguousRaw());
    const Tensor& src = materialized ? *materialized : *this;

    std::vector<size_t> output_shape;
    output_shape.reserve(src._shape.size());
    for (size_t i = 0; i < src._shape.size(); ++i) {
        if (i == static_cast<size_t>(dim)) {
            if (keepdim) output_shape.push_back(1);
        } else {
            output_shape.push_back(src._shape[i]);
        }
    }
    if (output_shape.empty()) output_shape = {1};

    Tensor result(ShapeTag{}, output_shape, _dtype, _device, !stableCPU(src));

#ifdef __APPLE__
    if (_device == DeviceType::kMPS) {
        MPS_flush_wait(true);
    }
#endif

    const size_t dim_size       = src._shape[dim];
    size_t pre_dim_elements     = 1;
    for (int i = 0; i < dim; ++i) pre_dim_elements *= src._shape[i];
    size_t post_dim_elements    = 1;
    for (size_t i = dim + 1; i < src._shape.size(); ++i) post_dim_elements *= src._shape[i];

    // 在连续张量中, dim 维步长恒为 post_dim_elements, 外部步长恒为 dim_size * post_dim_elements
    const size_t stride_dim     = post_dim_elements;
    const size_t pre_dim_stride = dim_size * post_dim_elements;
    const float inv_dim         = 1.0f / static_cast<float>(dim_size);

    // Preserve the historical empty-axis behavior of each dtype/backend.
    if (stableCPU(src) && dim_size) {
        reduceDenseCPU(src,pre_dim_elements,dim_size,post_dim_elements,result,true);
    } else switch (_dtype) {
    case DType::kFloat: {
        const float *data  = src.data_read<float>();
        float *result_data = result.data_write<float>();
        // 仅当最内维归约(post_dim_elements == 1)时, 每行 dim_size 个元素才是连续的
        if (post_dim_elements == 1) {
            ctorch::kernels::simd::reduce_rows_sum_f32(data, pre_dim_elements, dim_size, result_data);
            ctorch::kernels::simd::scale_f32(result_data, pre_dim_elements * post_dim_elements, inv_dim);
        } else {
            for (size_t i = 0; i < pre_dim_elements; ++i) {
                for (size_t k = 0; k < post_dim_elements; ++k) {
                    float sum = 0.0f;
                    for (size_t j = 0; j < dim_size; ++j) {
                        sum += data[i * pre_dim_stride + j * stride_dim + k];
                    }
                    result_data[i * post_dim_elements + k] = sum * inv_dim;
                }
            }
        }
        break;
    }
    case DType::kDouble: {
        const double *data  = src.data_read<double>();
        double *result_data = result.data_write<double>();
        const double inv_d  = 1.0 / static_cast<double>(dim_size);
        for (size_t i = 0; i < pre_dim_elements; ++i) {
            for (size_t k = 0; k < post_dim_elements; ++k) {
                double sum = 0.0;
                for (size_t j = 0; j < dim_size; ++j) {
                    sum += data[i * pre_dim_stride + j * stride_dim + k];
                }
                result_data[i * post_dim_elements + k] = sum * inv_d;
            }
        }
        break;
    }
    default:
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                    "mean: 不支持的数据类型");
    }

    // 反向传播: 节点连接到 *this (保留图拓扑), 但记录正确的连续归约步长
    if (AutoGrad::EnableGrad && requires_grad()) {
        auto result_ptr = std::make_shared<Tensor>(result);
        result_ptr->set_requires_grad(true);
        result.set_requires_grad(true);
        std::weak_ptr<Tensor> result_weak = result_ptr;
        AutoGrad::registerNode<DimReduceNode>(*this, result_weak);
        auto related = result_ptr->getRelatedNode();
        if (related) {
            result.setRelatedNode(related);
            auto node = std::dynamic_pointer_cast<DimReduceNode>(related);
            if (node) {
                node->setReduceMeta(static_cast<int>(dim), keepdim, dim_size, stride_dim,
                                    pre_dim_elements, post_dim_elements, pre_dim_stride, inv_dim);
            }
            related->setResultOwner(result_ptr);
        }
    }

    return result;
}

Tensor Tensor::mean(const std::vector<int> &dims, bool keepdim) const {
    return reduceAxes(*this,dims,keepdim,true);
}

Tensor Tensor::clamp(float min_val, float max_val) const {
    // [Fix 2026-09-16] 改用逐元素 max / min 算子组合，保证梯度可回传。
    //
    // 旧实现是「拷贝构造 + clone 存储 + 直接改数据」：
    //   1) `Tensor result(*this)` 的拷贝构造会把副本的 autograd 节点替换为新建的
    //      GradAccumulator（见 Tensor(const Tensor&) 中的 createGradAccumulator），
    //      副本随即与上游断开；
    //   2) 改写数据指针不注册任何 grad_fn。
    // 两者叠加使 clamp 的梯度链彻底断裂 —— 表现为 clamp 之后所有梯度恒为零，
    // 且不报错。与 operator/(float) 属同一类缺陷。
    //
    // clamp(x, lo, hi) ≡ min(max(x, lo), hi)，分别走 MaxNode / MinNode，
    // 梯度语义一致（区间内导数为 1，越界处置零）。
    //
    // 上下界按自身形状显式构造：调度器的逐元素二元算子要求两个操作数形状严格
    // 一致，此处不做隐式广播（标量对 [1,N] 也不接受）。对标量输入即构造 0 维
    // 同形张量，因此标量 clamp 同样可微。
    Tensor lower(ShapeTag{}, _shape, _dtype, _device);
    Tensor upper(ShapeTag{}, _shape, _dtype, _device);
    const std::size_t n = numel();
    float *lp = lower.data_write<float>();
    float *up = upper.data_write<float>();
    for (std::size_t i = 0; i < n; ++i) {
        lp[i] = min_val;
        up[i] = max_val;
    }
    return this->max(lower).min(upper);
}

Tensor Tensor::detach() const {
    Tensor result(*this);
    result._storage                      = _storage.clone();
    result._autograd_meta._requires_grad = false;
    result._autograd_meta._node.reset();
    result._autograd_meta._grad          = nullptr;

    return result;
}

Tensor Tensor::shallow() const {
    // Copy construction already shares storage and creates an independent leaf if needed.
    return Tensor(*this);
}

Tensor Tensor::to(DeviceType target_device) const {
    if (_device == target_device) {
        Tensor result(*this);
        connectLayout(result);
        return result;
    }
    if (!is_contiguous() || _storage_offset != 0 || _lazy) {
        return contiguous().to(target_device);
    }

    Tensor result(ShapeTag{}, _shape, _dtype, target_device);

    size_t bytes = checked_mul(numel(), dtypeSize(_dtype), "Tensor to(device) byte count overflow");

    // Storage::data<T>() 对 T=char 会触发 dtype 检查失败，因此按实际 dtype 取指针
    const char *src = nullptr;
    char *dst       = nullptr;
    switch (_dtype) {
    case DType::kFloat:
        src = reinterpret_cast<const char *>(_storage.data<float>());
        dst = reinterpret_cast<char *>(result._storage.data<float>());
        break;
    case DType::kDouble:
        src = reinterpret_cast<const char *>(_storage.data<double>());
        dst = reinterpret_cast<char *>(result._storage.data<double>());
        break;
    case DType::kInt:
        src = reinterpret_cast<const char *>(_storage.data<int32_t>());
        dst = reinterpret_cast<char *>(result._storage.data<int32_t>());
        break;
    case DType::kLong:
        src = reinterpret_cast<const char *>(_storage.data<int64_t>());
        dst = reinterpret_cast<char *>(result._storage.data<int64_t>());
        break;
    case DType::kBool:
        src = reinterpret_cast<const char *>(_storage.data<bool>());
        dst = reinterpret_cast<char *>(result._storage.data<bool>());
        break;
    default:
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE,
                                    "to(device): 未知数据类型");
    }

    if (!src || !dst) {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::MEMORY,
                                    "to(device): 无法获取源或目标存储指针");
    }

#ifdef __APPLE__
    if (_device == DeviceType::kMPS) {
        MPS_flush_wait(true);
    }
#endif

    if (_device == DeviceType::kCPU || target_device == DeviceType::kCPU) {
        std::memcpy(dst, src, bytes);
    } else {
        std::shared_ptr<DeviceAllocator> allocator =
            AllocatorManager::getInstance().getAllocator(target_device);
        if (allocator) {
            allocator->memcpy(dst, src, bytes, target_device, _device);
        } else {
            std::memcpy(dst, src, bytes);
        }
    }

    if (target_device == DeviceType::kMPS) {
        MPS_markBufferModified(static_cast<void *>(dst), bytes);
    }

    connectLayout(result);
    return result;
}

Tensor::~Tensor() {
    _autograd_meta._self.reset();
    detach_autograd();
}

Tensor Tensor::var() const {
    Tensor m = mean();
    Tensor diff = *this - m;
    Tensor sq = diff * diff;
    return sq.mean();
}

Tensor Tensor::var(int dim, bool keepdim) const {
    Tensor m = mean(dim, /*keepdim=*/true);
    Tensor diff = *this - m;
    Tensor sq = diff * diff;
    return sq.mean(dim, keepdim);
}

Tensor Tensor::var(const std::vector<int> &dims, bool keepdim) const {
    if (dims.empty()) return var();
    Tensor m = mean(dims, /*keepdim=*/true);
    Tensor diff = *this - m;
    Tensor sq = diff * diff;
    return sq.mean(dims, keepdim);
}

Tensor Tensor::std() const {
    return var().sqrt();
}

Tensor Tensor::std(int dim, bool keepdim) const {
    return var(dim, keepdim).sqrt();
}

Tensor Tensor::std(const std::vector<int> &dims, bool keepdim) const {
    return var(dims, keepdim).sqrt();
}

Tensor Tensor::view(std::initializer_list<size_t> shape) const {
    return reshape(std::vector<size_t>(shape));
}

Tensor Tensor::view(const std::vector<size_t> &shape) const {
    return reshape(shape);
}

Tensor Tensor::log_softmax(int dim) const {
    return softmax(dim).log();
}

Tensor Tensor::matmul_unified(const Tensor &other) const {
    return matmul(other);
}

namespace {
template <typename F>
static Tensor apply_unary_cpu_math(const Tensor &self, F &&f) {
    const Tensor src = self.is_contiguous() ? self : self.contiguous();
    Tensor result(ShapeTag{}, src.shape(), src.dtype(), src.device());
    const size_t n = src.numel();
    if (src.dtype() == DType::kFloat) {
        const float *in_ptr = src.data_read<float>();
        float *out_ptr = result.data_write<float>();
        if (in_ptr && out_ptr) {
            for (size_t i = 0; i < n; ++i) out_ptr[i] = static_cast<float>(f(in_ptr[i]));
        }
    } else if (src.dtype() == DType::kDouble) {
        const double *in_ptr = src.data_read<double>();
        double *out_ptr = result.data_write<double>();
        if (in_ptr && out_ptr) {
            for (size_t i = 0; i < n; ++i) out_ptr[i] = static_cast<double>(f(in_ptr[i]));
        }
    } else {
        CtorchError::throwException(ErrorPlatform::kGENERAL, ErrorType::DATATYPE, "不支持的数据类型");
    }
    return result;
}
} // namespace

Tensor Tensor::tan() const { return apply_unary_cpu_math(*this, [](auto x) { return std::tan(x); }); }
Tensor Tensor::asin() const { return apply_unary_cpu_math(*this, [](auto x) { return std::asin(x); }); }
Tensor Tensor::acos() const { return apply_unary_cpu_math(*this, [](auto x) { return std::acos(x); }); }
Tensor Tensor::atan() const { return apply_unary_cpu_math(*this, [](auto x) { return std::atan(x); }); }
Tensor Tensor::sinh() const { return apply_unary_cpu_math(*this, [](auto x) { return std::sinh(x); }); }
Tensor Tensor::cosh() const { return apply_unary_cpu_math(*this, [](auto x) { return std::cosh(x); }); }

