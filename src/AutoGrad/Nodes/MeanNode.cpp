#include "../GradientDemand.h"
/**
 * @file MeanNode.cpp
 * @brief 全 reduce mean 节点实现
 * @date 2026/09/06
 **/

#include "AutoGrad/Nodes/MeanNode.h"
#include "Tensor.h"
#include "Ctools.h"
#include "kernels/CPU-SIMD/ReduceSIMD.h"
#include "kernels/CPU/StableReduce.h"

using ctorch::kernels::cpu::meanGradient;

using ctorch::kernels::simd::fill_f32;

MeanNode::MeanNode(const std::vector<std::shared_ptr<Node>>& upStreamNodes, const std::vector<Tensor>& inputs)
    : Node(upStreamNodes, inputs) {}

MeanNode::MeanNode(std::vector<std::shared_ptr<Node>>&& upStreamNodes, std::vector<Tensor>&& inputs)
    : Node(std::move(upStreamNodes), std::move(inputs)) {}

MeanNode::MeanNode(const std::vector<std::shared_ptr<Node>>& upStreamNodes, const std::vector<Tensor>& inputs,
                   const std::weak_ptr<Tensor>& result)
    : Node(upStreamNodes, inputs, result) {}

MeanNode::MeanNode(std::vector<std::shared_ptr<Node>>&& upStreamNodes, std::vector<Tensor>&& inputs,
                   const std::weak_ptr<Tensor>& result)
    : Node(std::move(upStreamNodes), std::move(inputs), result) {}

std::vector<GradPack> MeanNode::backward(const std::vector<Tensor>& downStreamGrads) {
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
        g=meanGradient(g,n);
        Tensor grad(ShapeTag{},input.sizes(),input.dtype(),input.device(),false);
        std::fill_n(grad.data_write<double>(),n,g);
        ct::autograd::detail::emit(*this,ret,0,std::move(grad));
        return ret;
    }
    const float* gdata = downStreamGrads[0].data_read<float>();
    if (!gdata || input.numel() == 0) {
        return ret;
    }
    const float g = input.device()==DeviceType::kCPU
        ? meanGradient(gdata[0],input.numel())
        : gdata[0] / static_cast<float>(input.numel());

    // 全 reduce 反向: 把 g/n 广播(填满)到输入形状, NEON 4-wide 填充
    Tensor grad_input(ShapeTag{}, input.sizes(), input.dtype(), input.device(),
                      input.device() != DeviceType::kCPU || input.dtype() != DType::kFloat);
    fill_f32(grad_input.data_write<float>(), input.numel(), g);

    ct::autograd::detail::emit(*this,ret,0,std::move(grad_input));
    return ret;
}
