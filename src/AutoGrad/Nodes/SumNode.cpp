/**
 * @file SumNode.cpp
 * @brief 全 reduce sum 节点实现
 * @date 2026/09/06
 **/

#include "AutoGrad/Nodes/SumNode.h"
#include "Tensor.h"
#include "Ctools.h"
#include "kernels/CPU-SIMD/ReduceSIMD.h"

using ctorch::kernels::simd::fill_f32;

SumNode::SumNode(const std::vector<std::shared_ptr<Node>>& upStreamNodes, const std::vector<Tensor>& inputs)
    : Node(upStreamNodes, inputs) {}

SumNode::SumNode(std::vector<std::shared_ptr<Node>>&& upStreamNodes, std::vector<Tensor>&& inputs)
    : Node(std::move(upStreamNodes), std::move(inputs)) {}

SumNode::SumNode(const std::vector<std::shared_ptr<Node>>& upStreamNodes, const std::vector<Tensor>& inputs,
                 const std::weak_ptr<Tensor>& result)
    : Node(upStreamNodes, inputs, result) {}

SumNode::SumNode(std::vector<std::shared_ptr<Node>>&& upStreamNodes, std::vector<Tensor>&& inputs,
                 const std::weak_ptr<Tensor>& result)
    : Node(std::move(upStreamNodes), std::move(inputs), result) {}

std::vector<GradPack> SumNode::backward(const std::vector<Tensor>& downStreamGrads) {
    std::vector<GradPack> ret;
    if (downStreamGrads.empty() || _inputs.empty()) {
        return ret;
    }
    const Tensor& input = _inputs[0];
    if (input.device()==DeviceType::kCPU && input.dtype()==DType::kDouble) {
        const auto& incoming=downStreamGrads[0];
        const auto n=input.numel();
        if (!n) return ret;
        double g=incoming.dtype()==DType::kDouble ? incoming.data_read<double>()[0]
                                                   : incoming.data_read<float>()[0];
        Tensor grad(ShapeTag{},input.sizes(),input.dtype(),input.device(),false);
        std::fill_n(grad.data_write<double>(),n,g);
        ret.push_back(GradPack::single(_upStreamNodes[0],std::move(grad),0));
        return ret;
    }
    const float* gdata = downStreamGrads[0].data_read<float>();
    if (!gdata) {
        return ret;
    }
    float g = gdata[0];  // 下游标量梯度 dL/dc

    // 全 reduce 反向: 把标量 g 广播(填满)到输入形状, NEON 4-wide 填充
    Tensor grad_input(ShapeTag{}, input.sizes(), input.dtype(), input.device(), input.device()!=DeviceType::kCPU);
    fill_f32(grad_input.data_write<float>(), input.numel(), g);

    ret.push_back(GradPack::single(_upStreamNodes[0], std::move(grad_input), 0));
    return ret;
}
