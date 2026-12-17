#pragma once
#include <cstddef>
#include <random>
#include <vector>

#include "hnsw/dist.h"

namespace hnsw {

// HNSW 的一个节点
struct Node {
    int level = 0;                            // 该节点所在的最高层编号（从 0 开始）
    std::vector<float> vec;                   // 向量数据
    std::vector<std::vector<int>> neighbors;  // neighbors[l]：第 l 层的邻居 id 列表
};

class HnswIndex {
public:
    // dim: 向量维度; metric: 距离度量; M: 每层每个节点最多 M 个邻居; efConstruction: 构建时候选集大小
    HnswIndex(std::size_t dim, Metric metric,
              std::size_t M = 16, std::size_t efConstruction = 200);

    void addPoint(const float* vec);
    std::vector<Neighbor> searchKnn(const float* query, std::size_t k,
                                    std::size_t efSearch) const;

    std::size_t size() const { return nodes_.size(); }

private:
    std::size_t dim_;
    Metric metric_;
    std::size_t M_;   // 除第 0 层外，每层每个节点最多 M 个邻居
    std::size_t M0_;  // 第 0 层最多 2*M 个邻居
    std::size_t efConstruction_;

    int entryPoint_ = -1;  // 顶层入口节点 id
    int maxLevel_ = -1;    // 当前图的最高层编号

    std::vector<Node> nodes_;

    // 注意：搜索去重的 visited 数组已改为 searchLayer 内的 thread_local，
    // 这样 searchKnn 对 nodes_ 只读、对 thread_local 只写各自线程的副本，
    // 因此多个线程可以并发查询（配合服务层的 std::shared_mutex 读锁）。

    std::mt19937 rng_;
    std::uniform_real_distribution<float> uniform_;

    // M2 要实现的四个核心函数
    int randomLevel();                                        // 指数分布随机分配层级
    std::vector<int> searchLayer(const float* q,              // 单层贪心搜索
                                 const std::vector<int>& entryPoints,
                                 int ef, int layer) const;
    std::vector<int> selectNeighbors(const float* q,          // 启发式选邻
                                     const std::vector<int>& candidates,
                                     std::size_t M);
};

} // namespace hnsw
