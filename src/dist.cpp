#include "hnsw/dist.h"
#include <cmath>
#include <cstddef>

namespace hnsw {

float l2_sqr(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

float inner_product(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return -sum; // 内积越大越相似，取负以统一“越小越近”
}

float cosine(const float* a, const float* b, std::size_t dim) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0f || nb == 0.0f) return 1.0f;
    return 1.0f - dot / std::sqrt(na * nb);
}

float distance(const float* a, const float* b, std::size_t dim, Metric m) {
    switch (m) {
        case Metric::L2:           return l2_sqr(a, b, dim);
        case Metric::InnerProduct: return inner_product(a, b, dim);
        case Metric::Cosine:       return cosine(a, b, dim);
    }
    return 0.0f;
}

} // namespace hnsw
