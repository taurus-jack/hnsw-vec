#pragma once
#include <cstddef>
#include <vector>

#include "hnsw/dist.h"

namespace hnsw {

// 对 data（dim 维向量按行铺平）做暴力 KNN，返回按距离升序的 top-k。
// 这是后续 HNSW 的“标准答案 / 基线”，用来验证正确性和召回率。
std::vector<Neighbor> brute_force_search(
    const std::vector<float>& data, std::size_t dim,
    const float* query, std::size_t k, Metric metric);

} // namespace hnsw
