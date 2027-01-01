#include "../GradientDemand.h"
#include "AutoGrad/Nodes/DivNode.h"
#include "AutoGrad/Nodes/BroadcastUtils.h"

using ctorch::autograd::compute_broadcast_reduce_dims;

DivNode::DivNode(const std::vector<std::shared_ptr<Node>>& upStreamNodes,const std::vector<Tensor>& inputs) 
    : Node(upStreamNodes, inputs) {}

DivNode::DivNode(std::vector<std::shared_ptr<Node>>&& upStreamNodes, std::vector<Tensor>&& inputs)
    : Node(std::move(upStreamNodes), std::move(inputs)) {}

DivNode::DivNode(const std::vector<std::shared_ptr<Node>>& upStreamNodes,const std::vector<Tensor>& inputs,const std::weak_ptr<Tensor>& result) 
    : Node(upStreamNodes, inputs, result) {}

DivNode::DivNode(std::vector<std::shared_ptr<Node>>&& upStreamNodes, std::vector<Tensor>&& inputs, const std::weak_ptr<Tensor>& result)
    : Node(std::move(upStreamNodes), std::move(inputs), result) {}

std::vector<GradPack> DivNode::backward(const std::vector<Tensor>& downStreamGrads) {
    std::vector<GradPack> ret;

    if (_inputs.size() != 2) {
        CtorchError::error(ErrorPlatform::kAutoDiff, ErrorType::UNKNOWN, "DivNode: 输入数量错误");
        return ret;
    }
    if (downStreamGrads.empty()) {
        return ret;
    }
    
    const Tensor& numerator = _inputs[0];
    const Tensor& denominator = _inputs[1];

    // 零除检查：在 MPS 路径下，denominator.data_read<float>() 会先触发 MPS_flush_wait(true)，
    // 把 GPU buffer 同步到 host 后再读取。该检查在异步后端上是性能热点，未来可下放到
    // MPS shader 中通过 inf/nan 输出做后验检查。
    const float* denom_data = denominator.data_read<float>();
    for (size_t i = 0; i < denominator.numel(); ++i) {
        if (denom_data[i] == 0.0f) {
            CtorchError::throwException(ErrorPlatform::kAutoDiff, ErrorType::UNKNOWN, "DivNode: 分母为零");
        }
    }

    const Tensor& grad = downStreamGrads[0];
    
    if (ct::autograd::detail::needs(*this, 0)) {
        Tensor grad1 = grad / denominator;
        std::vector<int> reduce_dims1 = compute_broadcast_reduce_dims(numerator.sizes(), grad1.sizes());
        if (!reduce_dims1.empty()) {
            grad1 = grad1.sum(reduce_dims1);
        }
        if (grad1.sizes() != numerator.sizes()) {
            grad1 = grad1.reshapeNoGrad(numerator.sizes());
        }
        ret.push_back(GradPack::single(_upStreamNodes[0], std::move(grad1), 0));
    }
    if (ct::autograd::detail::needs(*this, 1)) {
        Tensor grad2 = -(_inputs[0] / (denominator * denominator)) * grad;
        std::vector<int> reduce_dims2 = compute_broadcast_reduce_dims(denominator.sizes(), grad2.sizes());
        if (!reduce_dims2.empty()) {
            grad2 = grad2.sum(reduce_dims2);
        }
        if (grad2.sizes() != denominator.sizes()) {
            grad2 = grad2.reshapeNoGrad(denominator.sizes());
        }
        ret.push_back(GradPack::single(_upStreamNodes[1], std::move(grad2), 1));
    }
    return ret;
}