#include "tinynet/tensor.hpp"
#include "tinynet/layers.hpp"
#include "tinynet/network.hpp"
#include "mnist_loader.hpp"
#include <iostream>
#include <iomanip>
#include <chrono>

class Adam {
public:
    float lr = 0.001f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    std::vector<Tensor<float>*> params;
    std::vector<Tensor<float>> m, v;
    int t = 0;

    Adam(std::vector<Tensor<float>*> p) : params(p) {
        for (auto p : params) { m.emplace_back(p->shape); v.emplace_back(p->shape); }
    }

    void step() {
        t++;
        for (size_t i = 0; i < params.size(); ++i) {
            auto& g = params[i]->grad->data;
            auto& mm = m[i].data;
            auto& vv = v[i].data;
            for (size_t j = 0; j < g.size(); ++j) {
                mm[j] = b1 * mm[j] + (1 - b1) * g[j];
                vv[j] = b2 * vv[j] + (1 - b2) * g[j] * g[j];
                float mhat = mm[j] / (1 - std::pow(b1, t));
                float vhat = vv[j] / (1 - std::pow(b2, t));
                params[i]->data[j] -= lr * mhat / (std::sqrt(vhat) + eps);
            }
        }
    }
};

int main() {
    auto train_img = load_images("data\\train-images.idx3-ubyte");
    auto train_lbl = load_labels("data\\train-labels.idx1-ubyte");
    auto test_img = load_images("data\\t10k-images.idx3-ubyte");
    auto test_lbl = load_labels("data\\t10k-labels.idx1-ubyte");

    Net net;
    Adam optim(net.parameters());

    const int epochs = 10;
    const int batch_size = 128;

    auto start = std::chrono::high_resolution_clock::now();

    for (int ep = 1; ep <= epochs; ++ep) {
        float loss_sum = 0;
        int correct = 0;

        for (int i = 0; i < 60000; i += batch_size) {
            int bs = std::min(batch_size, 60000 - i);
            Tensor<float> batch({ (size_t)bs, 784 }, true);

            for (int j = 0; j < bs; ++j) {
                std::copy(train_img[i + j].begin(), train_img[i + j].end(),
                    batch.data.begin() + j * 784);
            }

            for (auto p : net.parameters()) p->zero_grad();

            auto logits = net.forward(batch, true);
            std::vector<float> probs(logits.size());

            for (int j = 0; j < bs; ++j) {
                float max_l = logits.data[j * 10];
                for (int k = 1; k < 10; ++k) max_l = std::max(max_l, logits.data[j * 10 + k]);
                float sum_exp = 0;
                for (int k = 0; k < 10; ++k) sum_exp += std::exp(logits.data[j * 10 + k] - max_l);

                int target = train_lbl[i + j];
                loss_sum -= std::log(std::exp(logits.data[j * 10 + target] - max_l) / sum_exp + 1e-8f);

                int pred = 0;
                float best = -1e9f;
                for (int k = 0; k < 10; ++k) {
                    float p = std::exp(logits.data[j * 10 + k] - max_l) / sum_exp;
                    if (p > best) { best = p; pred = k; }
                    float grad = p;
                    if (k == target) grad -= 1;
                    logits.grad->data[j * 10 + k] = grad;
                }
                if (pred == target) correct++;
            }

            logits.backward();
            optim.step();
        }

        std::cout << "Epoch " << std::setw(2) << ep << "/10 | Loss: "
            << std::fixed << std::setprecision(4) << loss_sum / 60000
            << " | Train Acc: " << 100.0 * correct / 60000 << "%\n";
    }

    // Тест
    int test_correct = 0;
    for (size_t i = 0; i < test_img.size(); ++i) {
        Tensor<float> x({ 1, 784 });
        std::copy(test_img[i].begin(), test_img[i].end(), x.data.begin());
        auto logits = net.forward(x, false);
        int pred = std::max_element(logits.data.begin(), logits.data.end()) - logits.data.begin();
        if (pred == test_lbl[i]) test_correct++;
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto dur = std::chrono::duration_cast<std::chrono::seconds>(end - start);

    std::cout << "\nГотово! Test accuracy: " << 100.0 * test_correct / test_img.size()
        << "% за " << dur.count() << " секунд\n";
}