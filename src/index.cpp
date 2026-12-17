#include "hnsw/index.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

namespace hnsw {

HnswIndex::HnswIndex(std::size_t dim, Metric metric,
                     std::size_t M, std::size_t efConstruction)
    : dim_(dim), metric_(metric), M_(M), M0_(2 * M),
      efConstruction_(efConstruction),
      rng_(42), uniform_(0.0f, 1.0f) {}

int HnswIndex::randomLevel() {
    // 层级服从指数衰减：越高层越稀有。mL = 1/ln(M)。
    const double mL = 1.0 / std::log(static_cast<double>(M_));
    double r = uniform_(rng_);
    if (r <= 0.0) r = 1e-9;      // 防 U(0,1) 恰好抽到 0，避免 log(0)
    return static_cast<int>(-std::log(r) * mL);
}

std::vector<int> HnswIndex::searchLayer(const float* q,
                                        const std::vector<int>& entryPoints,
                                        int ef, int layer) const {
    using Item = std::pair<float, int>; // (dist, id)

    // candidates：小顶堆，最近的先探索
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> candidates;
    // results：大顶堆，保留最多 ef 个，堆顶是其中“最远的”
    std::priority_queue<Item> results;

    // thread_local：每个线程一份 visited / token，避免并发查询时相互踩踏。
    static thread_local std::vector<int> visited;
    static thread_local int visitToken = 0;
    if (visited.size() < nodes_.size()) visited.resize(nodes_.size(), 0);
    ++visitToken;
    if (visitToken == INT_MAX) {           // 极少见的溢出保护：重置标记
        std::fill(visited.begin(), visited.end(), 0);
        visitToken = 1;
    }
    const int token = visitToken;

    for (int ep : entryPoints) {
        if (ep < 0 || ep >= static_cast<int>(nodes_.size())) continue;
        if (visited[ep] == token) continue;
        visited[ep] = token;
        const float d = distance(nodes_[ep].vec.data(), q, dim_, metric_);
        candidates.push({d, ep});
        results.push({d, ep});
    }

    while (!candidates.empty()) {
        const auto [cd, cid] = candidates.top();
        candidates.pop();
        // 最近的待探索点都比结果里最远的还远，不可能再改进了
        if (cd > results.top().first) break;

        const auto& nbrs = nodes_[cid].neighbors[static_cast<std::size_t>(layer)];
        for (int e : nbrs) {
            if (visited[e] == token) continue;
            visited[e] = token;
            const float d = distance(nodes_[e].vec.data(), q, dim_, metric_);
            if (static_cast<int>(results.size()) < ef) {
                candidates.push({d, e});
                results.push({d, e});
            } else if (d < results.top().first) {
                candidates.push({d, e});
                results.push({d, e});
                results.pop(); // 弹掉最远的，保持 results 最多 ef 个
            }
        }
    }

    // 大顶堆 pop 出来是从远到近，反转成升序
    std::vector<int> out;
    out.reserve(results.size());
    while (!results.empty()) {
        out.push_back(results.top().second);
        results.pop();
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<int> HnswIndex::selectNeighbors(const float* q,
                                            const std::vector<int>& candidates,
                                            std::size_t M) {
    // 启发式：不是只取最近的 M 个，而是保留“方向多样”的邻居，提升图的可导航性
    std::vector<std::pair<float, int>> sorted; // (dist, id)
    sorted.reserve(candidates.size());
    for (int c : candidates) {
        sorted.push_back({distance(nodes_[c].vec.data(), q, dim_, metric_), c});
    }
    std::sort(sorted.begin(), sorted.end());

    std::vector<int> result;
    std::vector<int> discarded;
    for (const auto& [d, id] : sorted) {
        if (result.size() >= M) break;
        bool keep = true;
        // 若该候选离“已选邻居”比离 q 更近，说明它已被覆盖，丢弃
        for (int r : result) {
            if (distance(nodes_[id].vec.data(), nodes_[r].vec.data(), dim_, metric_) < d) {
                keep = false;
                break;
            }
        }
        if (keep) result.push_back(id);
        else discarded.push_back(id);
    }
    // 数量不够就用丢弃的补足
    for (int id : discarded) {
        if (result.size() >= M) break;
        result.push_back(id);
    }
    return result;
}

void HnswIndex::addPoint(const float* vec) {
    const int level = randomLevel();
    const int id = static_cast<int>(nodes_.size());

    Node node;
    node.level = level;
    node.vec.assign(vec, vec + dim_);
    node.neighbors.resize(level + 1);
    nodes_.push_back(std::move(node));

    if (entryPoint_ == -1) {          // 第一个点
        entryPoint_ = id;
        maxLevel_ = level;
        return;
    }

    // 从顶层贪心下降到 level+1 层，找到逐层入口
    int ep = entryPoint_;
    for (int lc = maxLevel_; lc > level; --lc) {
        const auto res = searchLayer(vec, {ep}, 1, lc);
        if (!res.empty()) ep = res[0];
    }

    // 在 0..level 层连接邻居
    std::vector<int> eps = {ep};
    for (int lc = std::min(level, maxLevel_); lc >= 0; --lc) {
        const std::size_t mmax = (lc == 0) ? M0_ : M_;
        const auto candidates = searchLayer(vec, eps,
                                            static_cast<int>(efConstruction_), lc);
        const auto selected = selectNeighbors(vec, candidates, mmax);

        for (int nb : selected) {                 // 双向连边
            nodes_[id].neighbors[lc].push_back(nb);
            if (nodes_[nb].neighbors[lc].size() < mmax) {
                nodes_[nb].neighbors[lc].push_back(id);
            } else {
                // 邻居满：预计算距离后保留最近的 mmax 个（比反复启发式快得多）
                std::vector<std::pair<float, int>> tmp;
                tmp.reserve(nodes_[nb].neighbors[lc].size() + 1);
                for (int e : nodes_[nb].neighbors[lc]) {
                    tmp.push_back({distance(nodes_[nb].vec.data(),
                                            nodes_[e].vec.data(), dim_, metric_), e});
                }
                tmp.push_back({distance(nodes_[nb].vec.data(), vec, dim_, metric_), id});
                std::sort(tmp.begin(), tmp.end());
                if (tmp.size() > mmax) tmp.resize(mmax);
                nodes_[nb].neighbors[lc].clear();
                for (const auto& p : tmp) nodes_[nb].neighbors[lc].push_back(p.second);
            }
        }
        eps = candidates;              // 下一层用完整候选集作入口
    }

    if (level > maxLevel_) {          // 新点更高，成为新入口
        maxLevel_ = level;
        entryPoint_ = id;
    }
}

std::vector<Neighbor> HnswIndex::searchKnn(const float* query, std::size_t k,
                                           std::size_t efSearch) const {
    if (nodes_.empty()) return {};

    int ep = entryPoint_;
    for (int lc = maxLevel_; lc > 0; --lc) {      // 从顶层贪心降到第 0 层
        const auto res = searchLayer(query, {ep}, 1, lc);
        if (!res.empty()) ep = res[0];
    }

    const auto candidates = searchLayer(query, {ep},
                                        static_cast<int>(efSearch), 0);
    std::vector<Neighbor> result;
    result.reserve(candidates.size());
    for (int id : candidates) {
        result.push_back({id, distance(nodes_[id].vec.data(), query, dim_, metric_)});
    }
    std::sort(result.begin(), result.end(),
              [](const Neighbor& a, const Neighbor& b) { return a.dist < b.dist; });
    if (result.size() > k) result.resize(k);
    return result;
}

} // namespace hnsw
