#pragma once
#include <cstddef>

namespace hnsw {

// 最近邻结果：节点 id 与距离
struct Neighbor {
    int id;
    float dist;
};

// 三种距离，统一约定“返回值越小 = 越相似 / 越近”。
enum class Metric {
    L2,           // 平方欧氏距离（越小越近）
    InnerProduct, // 返回 -内积（内积越大越相似，取负后越小越近）
    Cosine        // 1 - 余弦相似度（越小越近）
};

float l2_sqr(const float* a, const float* b, std::size_t dim);
float inner_product(const float* a, const float* b, std::size_t dim);
float cosine(const float* a, const float* b, std::size_t dim);

// 按 metric 分发，同样满足“越小越近”。
float distance(const float* a, const float* b, std::size_t dim, Metric m);

} // namespace hnsw
