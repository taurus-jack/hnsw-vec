# hnsw-vec

A from-scratch implementation of **HNSW** (Hierarchical Navigable Small World) for approximate nearest-neighbor search, in C++17 — now with an **HTTP serving layer, concurrent reads, Docker, and benchmark tooling**.

Vector search is the backbone of RAG, recommendation, and agent memory. Most people just `pip install faiss`; this project implements the index from first principles, then wraps it in a real service to understand how a vector search engine actually runs.

## Features

- Distance metrics: squared L2, inner product, cosine
- Hierarchical graph construction with exponential level assignment
- Greedy layer search using two heaps (min-heap candidates + capped max-heap results)
- Heuristic neighbor selection (diversity-preserving)
- Brute-force KNN baseline as the correctness / recall oracle
- **Thread-safe concurrent reads** (`thread_local` visited set + `std::shared_mutex`)
- **HTTP API**: `/health`, `/stats`, `/index`, `/search`
- **Docker** one-command deployment + a multi-threaded **benchmark client**

## Build

### Local (CMake)

Requires CMake >= 3.15 and a C++17 compiler (MSVC or GCC/Clang).

```powershell
cmake -B build
cmake --build build --config Release
.\build\Release\demo.exe        # 本地索引基准
.\build\Release\server.exe      # HTTP 服务（Windows）
```

On Linux: `./build/server --port 8080`.

### Docker (one command)

```bash
docker build -t hnsw-vec .
docker run -d --name hnsw-server -p 8080:8080 hnsw-vec
# or: docker compose up --build -d
```

> Note: if port 8080 is taken on the host (e.g. Steam's webhelper), use `-p 8081:8080` instead.

## HTTP API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/health` | liveness + index size |
| GET | `/stats` | index metadata (dim / metric / M / efConstruction) |
| POST | `/index` | build or replace the index |
| POST | `/search` | top-k nearest-neighbor query |

### Examples

Build an index of 50,000 random 64-dim vectors (server-side generation, useful for benchmarking):

```bash
curl -X POST http://127.0.0.1:8080/index \
  -H 'Content-Type: application/json' \
  -d '{"count":50000,"dim":64,"metric":"l2","M":16,"efConstruction":200}'
# -> {"indexed":50000,"dim":64,"metric":"l2"}
```

Build from your own vectors:

```bash
curl -X POST http://127.0.0.1:8080/index \
  -H 'Content-Type: application/json' \
  -d '{"dim":2,"metric":"l2","vectors":[[0,0],[1,1],[2,2]]}'
```

Search (optionally request recall against brute-force ground truth):

```bash
curl -X POST http://127.0.0.1:8080/search \
  -H 'Content-Type: application/json' \
  -d '{"query":[0.1,0.2],"k":2,"efSearch":50,"groundTruth":true}'
# -> {"results":[{"id":0,"dist":0.05},{"id":1,"dist":1.62}],"recall":1.0}
```

## Benchmark

### Index-level (single-threaded algorithm baseline)

200,000 random vectors, `dim = 64`, `k = 10`, 100 queries, Release build. Brute-force baseline: **5.77 ms / query**.

| efSearch | recall@10 | HNSW query (ms) | speedup vs brute force |
|----------|-----------|-----------------|------------------------|
| 20       | 0.276     | 0.33            | 17.6x                  |
| 50       | 0.442     | 0.59            | 9.7x                   |
| 100      | 0.616     | 0.99            | 5.8x                   |
| 200      | 0.771     | 1.68            | 3.4x                   |
| 400      | 0.897     | 3.09            | 1.9x                   |

Build time for 200k vectors: ~281 s (single-threaded, unoptimized build path).

### HTTP service (concurrent, inside Docker)

50,000 random vectors, `dim = 64`, L2, `M = 16`, `efConstruction = 200`, 8 client threads. Recall sampled 3× via `groundTruth: true`.

| efSearch | recall@10 | QPS (8 threads) | P50 (ms) | P95 (ms) | P99 (ms) |
|----------|-----------|-----------------|----------|----------|----------|
| 20       | 0.300     | 15,183          | 0.50     | 0.69     | 0.92     |
| 100      | 0.900     | 8,298           | 0.93     | 1.23     | 1.46     |
| 400      | 0.933     | 3,582           | 2.18     | 2.85     | 3.36     |

Index build for 50k vectors: **35.9 s**.

### Concurrency scaling

`efSearch = 100`, same dataset; the shared-mutex read path scales near-linearly with client threads:

| threads | QPS | P50 (ms) |
|---------|-----|----------|
| 1       | 937 | 1.02     |
| 8       | 8,298 | 0.93     |

## Architecture

```mermaid
flowchart LR
    Client[HTTP client] -->|POST /search| Server["hnsw-server<br/>(cpp-httplib)"]
    Client -->|POST /index| Server
    Server -->|shared_lock (concurrent read)| Index["HnswIndex<br/>searchKnn"]
    Server -->|unique_lock (exclusive write)| Builder["addPoint / build"]
    Index -->|thread_local visited| Visit["per-thread visited set"]
    Index --> Dist["L2 / InnerProduct / Cosine"]
    Index --> BF["brute_force_search<br/>(recall oracle)"]
```

## Structure

```
include/hnsw/      dist.h, bruteforce.h, index.h
src/               dist.cpp, bruteforce.cpp, index.cpp, main.cpp, server.cpp, bench_client.cpp
third_party/       httplib.h, nlohmann/json.hpp   (vendored, MIT)
Dockerfile         multi-stage build (gcc:14)
docker-compose.yml
```

## Design notes

- **Two-heap search**: `candidates` (min-heap, nearest first) drives exploration; `results` (max-heap capped at `ef`) keeps the best `ef` and evicts the worst in O(log ef).
- **Heuristic neighbor selection**: connects "diverse" directions instead of just the nearest M, improving graph navigability and recall.
- **Thread-safe concurrent reads**: the visited-set used to dedupe during search is a `thread_local` array (one per thread) instead of a shared mutable member, so `searchKnn` only reads `nodes_` while writing its own thread-local scratch. The service layer then guards the index with a `std::shared_mutex` — `shared_lock` for queries, `unique_lock` for builds — yielding near-linear read scaling.
- **Token-based visited set**: an early version allocated an O(n) visited array per search call, turning O(log n) queries into O(n); replaced with a reusable token-marked array (now per-thread).

## Dependencies

- [cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT) — header-only HTTP server/client, vendored.
- [nlohmann/json](https://github.com/nlohmann/json) (MIT) — header-only JSON, vendored.

## Limitations

- Scalar distance computation (no SIMD yet), single-threaded build.
- Recall is lower than heavily optimized libraries (e.g. hnswlib) at the same `efSearch`; the goal is a correct, understandable reference implementation rather than peak performance.
- In-memory only: no index persistence or sharding yet.
