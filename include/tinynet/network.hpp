#pragma once
#include "layers.hpp"
#include <vector>

struct Net {
    Linear l1{ 784, 512 }, l2{ 512, 256 }, l3{ 256, 10 };
    ReLU relu;
    Dropout dropout{ 0.3f };

    std::vector<Tensor<float>*> parameters() {
        return { &l1.W, &l1.b, &l2.W, &l2.b, &l3.W, &l3.b };
    }

    Tensor<float> forward(const Tensor<float>& x, bool training = true) {
        auto h1 = relu.forward(l1.forward(x));
        auto h1d = dropout.forward(h1, training);
        auto h2 = relu.forward(l2.forward(h1d));
        auto h2d = dropout.forward(h2, training);
        return l3.forward(h2d);
    }
};