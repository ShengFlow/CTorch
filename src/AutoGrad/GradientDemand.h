#pragma once
#include "AutoGrad/Node.h"

namespace ct::autograd::detail {
// One per BackwardContext. Keep only empty, bounded containers between calls.
// Do not publish partial gradients while a node's backward can still throw.
struct GradientScratch {
    std::vector<GradPack> pending;
    std::vector<std::vector<Tensor>> spare;

    std::vector<Tensor> take() {
        if (spare.empty()) return {};
        auto value=std::move(spare.back());
        spare.pop_back();
        return value;
    }
    void recycle(std::vector<Tensor>& v) {
        if (v.capacity()!=1 || spare.size()>=16) return;
        v.clear();
        spare.emplace_back(std::move(v));
    }
    void push(const std::shared_ptr<Node>& target, Tensor&& g, int i) {
        auto values=take();
        values.emplace_back(std::move(g));
        pending.push_back(GradPack{target,std::move(values),i});
    }
};
inline thread_local const Node* demandOwner = nullptr;
inline thread_local GradientScratch* destination = nullptr;
inline std::vector<GradPack> engineBackward(Node& node, const std::vector<Tensor>& grads,
                                            GradientScratch* scratch=nullptr) {
    struct Scope {
        const Node* previous;
        GradientScratch* output;
        ~Scope() { demandOwner=previous; destination=output; }
    } scope{demandOwner,destination};
    demandOwner=&node;
    destination=scratch;
    return node.backward(grads);
}
inline bool needs(const Node& node, size_t i) noexcept {
    return node.getUpStreamNodes()[i] || demandOwner != &node;
}
inline bool collecting(const Node& node) noexcept {
    return destination && demandOwner==&node;
}
// Opt in only from built-in single-gradient VJPs. Custom nodes and public calls
// retain the original vector<GradPack> interface and ownership.
inline void emit(const Node& node, std::vector<GradPack>& result, size_t i, Tensor&& grad) {
    auto& target=node.getUpStreamNodes()[i];
    if (collecting(node)) destination->push(target,std::move(grad),static_cast<int>(i));
    else result.push_back(GradPack::single(target,std::move(grad),static_cast<int>(i)));
}
}
