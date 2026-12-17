#include "hnsw/bruteforce.h"
#include "hnsw/index.h"

#include "httplib.h"
#include "nlohmann/json.hpp"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
using namespace hnsw;

namespace {

// 服务全局状态：一把 shared_mutex 保护“索引 + 原始向量”。
// 查询只读 -> shared_lock（并发）；构建写 -> unique_lock（独占）。
struct ServiceState {
    std::shared_mutex mtx;
    std::unique_ptr<HnswIndex> index;
    std::vector<float> raw;    // 铺平的原始向量，供 brute-force 真值对比
    std::size_t dim = 0;
    Metric metric = Metric::L2;
    std::size_t M = 16;
    std::size_t efConstruction = 200;
};

Metric parse_metric(const std::string& s) {
    if (s == "l2" || s == "L2") return Metric::L2;
    if (s == "ip" || s == "inner_product" || s == "InnerProduct") return Metric::InnerProduct;
    if (s == "cos" || s == "cosine" || s == "Cosine") return Metric::Cosine;
    throw std::invalid_argument("unknown metric: " + s);
}

const char* metric_name(Metric m) {
    switch (m) {
        case Metric::L2:           return "l2";
        case Metric::InnerProduct: return "inner_product";
        case Metric::Cosine:       return "cosine";
    }
    return "unknown";
}

std::vector<float> parse_vector(const json& arr, std::size_t expected_dim) {
    if (!arr.is_array()) throw std::invalid_argument("vector must be an array");
    std::vector<float> v;
    v.reserve(arr.size());
    for (const auto& x : arr) v.push_back(x.get<float>());
    if (expected_dim != 0 && v.size() != expected_dim)
        throw std::invalid_argument("vector dimension mismatch");
    return v;
}

} // namespace

int main(int argc, char** argv) {
    int port = 8080;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--port" || a == "-p") && i + 1 < argc) port = std::atoi(argv[++i]);
    }

    ServiceState svc;
    httplib::Server srv;

    // 任何 handler 抛出的异常统一转成 400 + JSON 错误信息
    srv.set_exception_handler([](const httplib::Request&, httplib::Response& res,
                                 std::exception_ptr ep) {
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json{{"error", e.what()}}.dump(), "application/json");
        }
    });

    srv.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
        std::shared_lock lock(svc.mtx);
        res.set_content(json{{"status", "ok"},
                             {"size", svc.index ? svc.index->size() : 0}}.dump(),
                        "application/json");
    });

    srv.Get("/stats", [&](const httplib::Request&, httplib::Response& res) {
        std::shared_lock lock(svc.mtx);
        json j;
        j["size"] = svc.index ? svc.index->size() : 0;
        j["dim"] = svc.dim;
        j["metric"] = metric_name(svc.metric);
        j["M"] = svc.M;
        j["efConstruction"] = svc.efConstruction;
        res.set_content(j.dump(), "application/json");
    });

    // 构建索引，两种模式：
    //   1) {"count": N, "dim": D, "metric": "l2", "M":16, "efConstruction":200}  -> 随机生成 N 个向量
    //   2) {"dim": D, "metric": "l2", "vectors": [[...], ...]}                   -> 自定义数据
    srv.Post("/index", [&](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body);
        std::unique_lock lock(svc.mtx);  // 构建期间独占写锁

        svc.dim = body.at("dim").get<std::size_t>();
        svc.metric = parse_metric(body.value("metric", "l2"));
        svc.M = body.value("M", json(16)).get<std::size_t>();
        svc.efConstruction = body.value("efConstruction", json(200)).get<std::size_t>();

        svc.index = std::make_unique<HnswIndex>(svc.dim, svc.metric, svc.M, svc.efConstruction);
        svc.raw.clear();

        std::size_t count = 0;
        if (body.contains("vectors")) {
            const auto& vecs = body["vectors"];
            if (!vecs.is_array()) throw std::invalid_argument("vectors must be an array");
            for (const auto& row : vecs) {
                std::vector<float> v = parse_vector(row, svc.dim);
                svc.raw.insert(svc.raw.end(), v.begin(), v.end());
                svc.index->addPoint(v.data());
                ++count;
            }
        } else {
            count = body.at("count").get<std::size_t>();
            std::mt19937 rng(42);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> v(svc.dim);
            svc.raw.reserve(count * svc.dim);
            for (std::size_t i = 0; i < count; ++i) {
                for (auto& x : v) x = dist(rng);
                svc.raw.insert(svc.raw.end(), v.begin(), v.end());
                svc.index->addPoint(v.data());
            }
        }

        res.set_content(json{{"indexed", count},
                             {"dim", svc.dim},
                             {"metric", metric_name(svc.metric)}}.dump(),
                        "application/json");
    });

    // 查询：{"query": [...], "k": 10, "efSearch": 100, "groundTruth": false}
    srv.Post("/search", [&](const httplib::Request& req, httplib::Response& res) {
        json body = json::parse(req.body);
        std::shared_lock lock(svc.mtx);  // 并发读

        if (!svc.index) throw std::runtime_error("index not built yet, POST /index first");

        std::vector<float> q = parse_vector(body.at("query"), svc.dim);
        std::size_t k = body.value("k", json(10)).get<std::size_t>();
        std::size_t ef = body.value("efSearch", json(100)).get<std::size_t>();

        std::vector<Neighbor> results = svc.index->searchKnn(q.data(), k, ef);

        json arr = json::array();
        for (const auto& n : results) arr.push_back({{"id", n.id}, {"dist", n.dist}});
        json resp{{"results", arr}};

        // 可选：返回本次查询相对暴力真值的 recall@k（用于单次验证，压测时关闭）
        if (body.value("groundTruth", false)) {
            auto truth = brute_force_search(svc.raw, svc.dim, q.data(), k, svc.metric);
            int hit = 0;
            for (const auto& h : results)
                for (const auto& t : truth)
                    if (h.id == t.id) { ++hit; break; }
            resp["recall"] = k ? static_cast<double>(hit) / k : 0.0;
        }

        res.set_content(resp.dump(), "application/json");
    });

    std::printf("HNSW server listening on 0.0.0.0:%d\n", port);
    if (!srv.listen("0.0.0.0", port)) {
        std::fprintf(stderr, "listen failed on port %d\n", port);
        return 1;
    }
    return 0;
}
