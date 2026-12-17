#include "httplib.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;

int main(int argc, char** argv) {
    std::string url = "http://127.0.0.1:8080";
    int threads = 8;
    long queries_per_thread = 1000;
    int k = 10;
    int efSearch = 100;
    int dim = 64;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--url") url = next();
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--queries") queries_per_thread = std::atol(next().c_str());
        else if (a == "--k") k = std::atoi(next().c_str());
        else if (a == "--efSearch") efSearch = std::atoi(next().c_str());
        else if (a == "--dim") dim = std::atoi(next().c_str());
    }

    // 预检：确认服务可达
    {
        httplib::Client cli(url);
        cli.set_connection_timeout(5);
        auto h = cli.Get("/health");
        if (!h || h->status != 200) {
            std::fprintf(stderr, "server not reachable at %s (POST /index first?)\n", url.c_str());
            return 1;
        }
    }

    std::atomic<long> ok{0}, err{0};
    std::vector<std::vector<double>> all_lat(threads);
    std::vector<std::thread> pool;

    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t]() {
            httplib::Client cli(url);   // 每个线程独立 client（httplib Client 非线程安全）
            cli.set_connection_timeout(10);
            cli.set_read_timeout(10);

            std::mt19937 rng(42 + t);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> q(dim);
            auto& lat = all_lat[t];
            lat.reserve(queries_per_thread);

            for (long i = 0; i < queries_per_thread; ++i) {
                for (auto& x : q) x = dist(rng);
                json body{{"query", q}, {"k", k}, {"efSearch", efSearch}};

                const auto a = std::chrono::steady_clock::now();
                auto res = cli.Post("/search", body.dump(), "application/json");
                const auto b = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(b - a).count();

                if (res && res->status == 200) { ++ok; lat.push_back(ms); }
                else { ++err; }
            }
        });
    }
    for (auto& th : pool) th.join();
    const auto t1 = std::chrono::steady_clock::now();

    std::vector<double> lat;
    for (auto& v : all_lat) lat.insert(lat.end(), v.begin(), v.end());
    std::sort(lat.begin(), lat.end());

    const double elapsed = std::chrono::duration<double>(t1 - t0).count();
    const double qps = elapsed > 0 ? ok.load() / elapsed : 0.0;
    auto pct = [&](double p) {
        if (lat.empty()) return 0.0;
        std::size_t idx = static_cast<std::size_t>(p * lat.size());
        if (idx >= lat.size()) idx = lat.size() - 1;
        return lat[idx];
    };

    std::printf("=== HNSW HTTP benchmark ===\n");
    std::printf("url=%s threads=%d queries/thread=%ld k=%d efSearch=%d dim=%d\n",
                url.c_str(), threads, queries_per_thread, k, efSearch, dim);
    std::printf("ok=%ld err=%ld elapsed=%.2fs QPS=%.1f\n", ok.load(), err.load(), elapsed, qps);
    std::printf("latency(ms): P50=%.3f P95=%.3f P99=%.3f\n", pct(0.50), pct(0.95), pct(0.99));
    return 0;
}
