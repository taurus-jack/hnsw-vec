#include "hnsw/bruteforce.h"

#include <algorithm>
#include <cstddef>
#include <queue>
#include <utility>
#include <vector>

namespace hnsw {

std::vector<Neighbor> brute_force_search(
    const std::vector<float>& data, std::size_t dim,
    const float* query, std::size_t k, Metric metric) {

    using Item = std::pair<float, int>; // (dist, id)
    std::priority_queue<Item> heap;     // 大顶堆：堆顶是保留的 k 个里“最远”的

    const std::size_t n = data.size() / dim;
    for (std::size_t i = 0; i < n; ++i) {
        const float d = distance(&data[i * dim], query, dim, metric);
        if (heap.size() < k) {
            heap.push({d, static_cast<int>(i)});
        } else if (d < heap.top().first) {
            heap.pop();
            heap.push({d, static_cast<int>(i)});
        }
    }

    std::vector<Neighbor> result;
    result.reserve(heap.size());
    while (!heap.empty()) {
        result.push_back({heap.top().second, heap.top().first});
        heap.pop();
    }
    std::reverse(result.begin(), result.end()); // 从远到近 → 升序
    return result;
}

} // namespace hnsw
