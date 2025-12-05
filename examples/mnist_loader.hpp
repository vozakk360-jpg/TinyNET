#pragma once
#include <vector>
#include <fstream>
#include <iostream>
#include <algorithm>

inline uint32_t bswap32(uint32_t x) {
    return ((x & 0xFF) << 24) |
        ((x & 0xFF00) << 8) |
        ((x & 0xFF0000) >> 8) |
        ((x & 0xFF000000) >> 24);
}

std::vector<std::vector<float>> load_images(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << path << std::endl; exit(1); }

    uint32_t magic, n, rows, cols;
    f.read((char*)&magic, 4); magic = bswap32(magic);
    f.read((char*)&n, 4);     n = bswap32(n);
    f.read((char*)&rows, 4);  rows = bswap32(rows);
    f.read((char*)&cols, 4);  cols = bswap32(cols);

    std::vector<std::vector<float>> imgs(n, std::vector<float>(784));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 784; ++j) {
            unsigned char p; f.read((char*)&p, 1);
            imgs[i][j] = p / 255.0f;
        }
    return imgs;
}

std::vector<int> load_labels(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::cerr << "Cannot open " << path << std::endl; exit(1); }

    uint32_t magic, n;
    f.read((char*)&magic, 4); magic = bswap32(magic);
    f.read((char*)&n, 4);     n = bswap32(n);

    std::vector<int> labels(n);
    for (int i = 0; i < n; ++i) {
        unsigned char l; f.read((char*)&l, 1);
        labels[i] = l;
    }
    return labels;
}