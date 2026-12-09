# hnsw-vec

A from-scratch implementation of **HNSW** (Hierarchical Navigable Small World) for approximate nearest-neighbor search, in C++17.

Vector search is the backbone of RAG, recommendation, and agent memory. Most people just `pip install faiss`; this project implements the index from first principles to understand how it actually works.

## Features

- Distance metrics: squared L2, inner product, cosine
- Hierarchical graph construction with exponential level assignment
- Greedy layer search using two heaps (min-heap candidates + capped max-heap results)
- Heuristic neighbor selection (diversity-preserving)
- Brute-force KNN baseline as the correctness / recall oracle
- Benchmark: recall@k vs. speedup tradeoff

## Build

Requires CMake >= 3.15 and a C++17 compiler (MSVC or GCC).

```powershell
cmake -B build
cmake --build build --config Release
.\build\Release\demo.exe
```

## Benchmark

200,000 random vectors, `dim = 64`, `k = 10`, 100 queries, single-threaded, Release build. Brute-force baseline: **5.77 ms / query**.

| efSearch | recall@10 | HNSW query (ms) | speedup vs brute force |
|----------|-----------|-----------------|------------------------|
| 20       | 0.276     | 0.33            | 17.6x                  |
| 50       | 0.442     | 0.59            | 9.7x                   |
| 100      | 0.616     | 0.99            | 5.8x                   |
| 200      | 0.771     | 1.68            | 3.4x                   |
| 400      | 0.897     | 3.09            | 1.9x                   |

Build time for 200k vectors: ~281 s (single-threaded, unoptimized build path).

## Structure

```
include/hnsw/   dist.h, bruteforce.h, index.h
src/            dist.cpp, bruteforce.cpp, index.cpp, main.cpp
```

## Design notes

- **Two-heap search**: `candidates` (min-heap, nearest first) drives exploration; `results` (max-heap capped at `ef`) keeps the best `ef` and evicts the worst in O(log ef).
- **Heuristic neighbor selection**: connects "diverse" directions instead of just the nearest M, improving graph navigability and recall.
- **Token-based visited set**: an early version allocated an O(n) visited array per search call, turning O(log n) queries into O(n); replaced with a reusable token-marked array.

## Limitations

- Scalar distance computation (no SIMD yet), single-threaded build.
- Recall is lower than heavily optimized libraries (e.g. hnswlib) at the same `efSearch`; the goal is a correct, understandable reference implementation rather than peak performance.
