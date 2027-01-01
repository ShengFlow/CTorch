#include "../GradientDemand.h"
#include "AutoGrad/Nodes/MaxNode.h"

MaxNode::MaxNode(const std::vector<std::shared_ptr<Node>>& upStreamNodes, const std::vector<Tensor>& inputs)
    : Node(upStreamNodes, inputs) {}

MaxNode::MaxNode(std::vector<std::shared_ptr<Node>>&& upStreamNodes, std::vector<Tensor>&& inputs)
    : Node(std::move(upStreamNodes), std::move(inputs)) {}

MaxNode::MaxNode(const std::vector<std::shared_ptr<Node>>& upStreamNodes, const std::vector<Tensor>& inputs,
            const std::weak_ptr<Tensor>& result)
    : Node(upStreamNodes, inputs, result) {}

MaxNode::MaxNode(std::vector<std::shared_ptr<Node>>&& upStreamNodes, std::vector<Tensor>&& inputs,
            const std::weak_ptr<Tensor>& result)
    : Node(std::move(upStreamNodes), std::move(inputs), result) {}

std::vector<GradPack> MaxNode::backward(const std::vector<Tensor>& downStreamGrads) {
    std::vector<GradPack> ret;

    if (_inputs.size() != 2) {
        return ret;
    }
    if (downStreamGrads.empty()) {
        return ret;
    }

    const Tensor& a = _inputs[0];
    const Tensor& b = _inputs[1];
    const Tensor& grad_out = downStreamGrads[0];
    
    if (ct::autograd::detail::needs(*this, 0)) {
        Tensor value = (a >= b) * grad_out;
        ret.push_back(GradPack::single(_upStreamNodes[0], std::move(value), 0));
    }
    if (ct::autograd::detail::needs(*this, 1)) {
        Tensor value = (a < b) * grad_out;
        ret.push_back(GradPack::single(_upStreamNodes[1], std::move(value), 1));
    }
    return ret;
}
