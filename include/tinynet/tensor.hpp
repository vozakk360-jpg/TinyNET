#pragma once
#include <cassert>
#include <cstdint>
#include <vector>
#include <memory>
#include <functional>
#include <random>
#include <iostream>
#include <iomanip>
#include <cmath> 

template<typename T = float>
struct Tensor {
    std::vector<T> data;
    std::vector<size_t> shape;
    std::shared_ptr<Tensor> grad;
    std::function<void()> backward_fn;
    bool requires_grad = false;

    Tensor(std::vector<size_t> s, bool req_grad = false) : shape(std::move(s)), requires_grad(req_grad) {
        size_t sz = 1; for (auto d : shape) sz *= d;
        data.assign(sz, T(0));
        if (req_grad) grad = std::make_shared<Tensor>(shape);
    }

    size_t size() const { return data.size(); }
    size_t rows() const { return shape[0]; }
    size_t cols() const { return shape.size() > 1 ? shape[1] : 1; }

    void zero_grad() { if (grad) std::fill(grad->data.begin(), grad->data.end(), T(0)); }

    void backward() {
        if (!requires_grad || !grad) return;
        std::fill(grad->data.begin(), grad->data.end(), T(1));
        if (backward_fn) backward_fn();
    }

    static Tensor matmul(const Tensor& a, const Tensor& b) {
        assert(a.shape.size() == 2 && b.shape.size() == 2 && a.shape[1] == b.shape[0]);
        Tensor c({ a.rows(), b.cols() }, a.requires_grad || b.requires_grad);
        for (size_t i = 0; i < a.rows(); ++i)
            for (size_t j = 0; j < b.cols(); ++j)
                for (size_t k = 0; k < a.cols(); ++k)
                    c.data[i * c.cols() + j] += a.data[i * a.cols() + k] * b.data[k * b.cols() + j];

        if (c.requires_grad) {
            c.backward_fn = [=]() {
                // dA = dc @ b.T
                for (size_t i = 0; i < a.rows(); ++i)
                    for (size_t k = 0; k < a.cols(); ++k) {
                        T sum = 0;
                        for (size_t j = 0; j < b.cols(); ++j)
                            sum += c.grad->data[i * c.cols() + j] * b.data[k * b.cols() + j];
                        a.grad->data[i * a.cols() + k] += sum;
                    }
                // dB = a.T @ dc
                for (size_t k = 0; k < a.cols(); ++k)
                    for (size_t j = 0; j < b.cols(); ++j) {
                        T sum = 0;
                        for (size_t i = 0; i < a.rows(); ++i)
                            sum += a.data[i * a.cols() + k] * c.grad->data[i * c.cols() + j];
                        b.grad->data[k * b.cols() + j] += sum;
                    }
                };
        }
        return c;
    }

    static Tensor relu(const Tensor& x) {
        Tensor out(x.shape, x.requires_grad);
        for (size_t i = 0; i < x.size(); ++i)
            out.data[i] = x.data[i] > 0 ? x.data[i] : T(0);

        if (out.requires_grad) {
            out.backward_fn = [=]() {
                for (size_t i = 0; i < x.size(); ++i)
                    if (x.data[i] > 0) x.grad->data[i] += out.grad->data[i];
                };
        }
        return out;
    }

    Tensor operator+(const Tensor& other) const {
        assert(shape == other.shape);
        Tensor out(shape, requires_grad || other.requires_grad);
        for (size_t i = 0; i < size(); ++i) out.data[i] = data[i] + other.data[i];
        if (out.requires_grad) {
            out.backward_fn = [=]() {
                for (size_t i = 0; i < size(); ++i) {
                    this->grad->data[i] += out.grad->data[i];
                    other.grad->data[i] += out.grad->data[i];
                }
                };
        }
        return out;
    }
};

inline Tensor<float> randn(std::vector<size_t> shape, float scale = 0.01f) {
    static std::mt19937 gen(std::random_device{}());
    std::normal_distribution<float> dist(0, 1);
    Tensor<float> t(shape, true);
    for (auto& v : t.data) v = dist(gen) * scale;
    return t;
}