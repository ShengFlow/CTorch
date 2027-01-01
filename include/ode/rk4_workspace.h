#pragma once

#include <cstddef>
#include <vector>

namespace ct::ode::detail {

// 每次调用独占；栈区只读已写入的元素。超限时才分配。
template <std::size_t Capacity>
struct RK4Scratch {
    double local[Capacity];
    std::vector<double> large;
    double *get(std::size_t size) {
        if (size <= Capacity) return local;
        large.resize(size);
        return large.data();
    }
};

}  // namespace ct::ode::detail
