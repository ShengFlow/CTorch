#pragma once
#include "AutoGrad/Node.h"

namespace ct::autograd::detail {
// Public Node::backward callers may inspect every slot, including null targets.
// Only the engine discards those packs. Track the exact active node, not just
// a global "in backward" bit. Nested calls and exceptions restore the caller.
inline thread_local const Node* demandOwner = nullptr;
inline std::vector<GradPack> engineBackward(Node& node, const std::vector<Tensor>& grads) {
    struct Scope {
        const Node* previous;
        ~Scope() { demandOwner = previous; }
    } scope{demandOwner};
    demandOwner = &node;
    return node.backward(grads);
}

inline bool needs(const Node& node, size_t i) noexcept {
    return node.getUpStreamNodes()[i] || demandOwner != &node;
}
} // namespace ct::autograd::detail
