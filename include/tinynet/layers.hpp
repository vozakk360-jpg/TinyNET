#pragma once
#include "tensor.hpp"
#include <cassert>
#include <cstdint>

struct Linear {
    Tensor<float> W, b;
    Tensor<float>* last_input = nullptr;

    Linear(size_t in, size_t out) : W(randn({ in, out })), b(randn({ 1, out })) {
        W.requires_grad = b.requires_grad = true;
    }

    Tensor<float> forward(const Tensor<float>& x) {
        last_input = const_cast<Tensor<float>*>(&x);
        auto wx = Tensor<float>::matmul(x, W);
        return wx + b;
    }
};

struct ReLU {
    static Tensor<float> forward(const Tensor<float>& x) { return Tensor<float>::relu(x); }
};
struct Dropout {
    float rate;
    std::vector<bool> mask;
    Dropout(float r = 0.2f) : rate(r) {}

    Tensor<float> forward(const Tensor<float>& x, bool training = true) {
        if (!training || rate == 0.0f) return x;
        mask.assign(x.size(), false);
        static std::mt19937 gen(std::random_device{}());
        std::bernoulli_distribution d(1.0f - rate);
        Tensor<float> out(x.shape, x.requires_grad);
        for (size_t i = 0; i < x.size(); ++i) {
            mask[i] = d(gen);
            out.data[i] = mask[i] ? x.data[i] / (1.0f - rate) : 0;
        }
        if (out.requires_grad) {
            out.backward_fn = [=]() {
                for (size_t i = 0; i < x.size(); ++i)
                    if (mask[i]) x.grad->data[i] += out.grad->data[i] / (1.0f - rate);
                };
        }
        return out;
    }
};