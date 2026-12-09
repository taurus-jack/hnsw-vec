#include "hnsw/bruteforce.h"
#include "hnsw/dist.h"
#include "hnsw/index.h"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

using namespace hnsw;

static double measure(const std::vector<float>& data, std::size_t dim,
                      const std::vector<float>& queries, std::size_t k,
                      HnswIndex& index, std::size_t efSearch, double& recall) {
    double hnsw_ms = 0, recall_sum = 0;
    const std::size_t nq = queries.size() / dim;
    for (std::size_t q = 0; q < nq; ++q) {
        const float* qv = &queries[q * dim];

        const auto a = std::chrono::steady_clock::now();
        const auto hnsw_res = index.searchKnn(qv, k, efSearch);
        const auto b = std::chrono::steady_clock::now();
        hnsw_ms += std::chrono::duration<double, std::milli>(b - a).count();

        const auto brute_res = brute_force_search(data, dim, qv, k, Metric::L2);
        int hit = 0;
        for (const auto& hn : hnsw_res) {
            for (const auto& br : brute_res) {
                if (hn.id == br.id) { ++hit; break; }
            }
        }
        recall_sum += static_cast<double>(hit) / k;
    }
    recall = recall_sum / nq;
    return hnsw_ms / nq;
}

int main() {
    const std::size_t dim = 64;
    const std::size_t n = 200000;
    const std::size_t k = 10;
    const std::size_t nq = 100;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> data(n * dim);
    for (float& v : data) v = dist(rng);

    const auto t0 = std::chrono::steady_clock::now();
    HnswIndex index(dim, Metric::L2, 16, 200);
    for (std::size_t i = 0; i < n; ++i) index.addPoint(&data[i * dim]);
    const auto t1 = std::chrono::steady_clock::now();
    std::printf("构建 %zu 向量耗时: %.1f s\n", n,
                std::chrono::duration<double>(t1 - t0).count());

    std::vector<float> queries(nq * dim);
    for (float& v : queries) v = dist(rng);

    double brute_ms = 0;
    for (std::size_t q = 0; q < nq; ++q) {
        const auto a = std::chrono::steady_clock::now();
        brute_force_search(data, dim, &queries[q * dim], k, Metric::L2);
        const auto b = std::chrono::steady_clock::now();
        brute_ms += std::chrono::duration<double, std::milli>(b - a).count();
    }
    brute_ms /= nq;

    std::printf("暴力平均查询耗时: %.4f ms\n\n", brute_ms);
    std::printf("  efSearch | recall@10 | HNSW查询(ms) | 加速比\n");
    for (std::size_t ef : {20, 50, 100, 200, 400}) {
        double recall = 0;
        const double hnsw = measure(data, dim, queries, k, index, ef, recall);
        std::printf("  %8zu |  %.4f  |   %.4f    |  %.1fx\n",
                    ef, recall, hnsw, brute_ms / hnsw);
    }
    return 0;
}
