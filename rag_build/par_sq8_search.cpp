// Exhaustive, scaled inner-product search without expanding the memmapped index.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

struct Match {
    float score = -std::numeric_limits<float>::infinity();
    int64_t id = -1;
};

void insert(Match* best, int k, Match candidate) {
    for (int i = 0; i < k; ++i) {
        if (candidate.score > best[i].score ||
            (candidate.score == best[i].score && candidate.id < best[i].id)) {
            std::swap(candidate, best[i]);
        }
    }
}

}  // namespace

extern "C" void par_rank_sq8(const int8_t* codes, const float* scales, const float* queries,
                             int64_t rows, int dimensions, int count, int k, int threads,
                             int64_t* ids, float* scores) {
    std::vector<Match> best(count * k);
#pragma omp parallel num_threads(threads)
    {
        std::vector<Match> local(count * k);
#pragma omp for schedule(static)
        for (int64_t row = 0; row < rows; ++row) {
            const int8_t* code = codes + row * dimensions;
            for (int q = 0; q < count; ++q) {
                const float* query = queries + q * dimensions;
                float dot = 0;
#pragma omp simd reduction(+:dot)
                for (int d = 0; d < dimensions; ++d) {
                    dot += query[d] * code[d];
                }
                const float score = dot * scales[row];
                Match* top = local.data() + q * k;
                if (score >= top[k - 1].score) {
                    insert(top, k, {score, row});
                }
            }
        }
#pragma omp critical
        for (int q = 0; q < count; ++q) {
            for (int i = 0; i < k; ++i) {
                const Match candidate = local[q * k + i];
                if (candidate.id >= 0) {
                    insert(best.data() + q * k, k, candidate);
                }
            }
        }
    }
    for (int i = 0; i < count * k; ++i) {
        scores[i] = best[i].score;
        ids[i] = best[i].id;
    }
}
