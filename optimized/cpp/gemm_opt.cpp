// optimized/cpp/gemm_opt.cpp
// Usage: ./gemm_opt N num_threads
// Optimized GEMM: OpenMP + blocking + AVX2 inner micro-kernel + first-touch allocation

#include <bits/stdc++.h>
#include <immintrin.h>
#include <omp.h>
using namespace std;

static inline int ceil_div(int a, int b){ return (a + b - 1) / b; }

void matmul_blocked_avx2(const double* A, const double* B, double* C, int N, int BI, int BK, int BJ) {
    // Blocks: i [0..N) step BI, k [0..N) step BK, j [0..N) step BJ
    // Assumes row-major storage: A[i*N + k], B[k*N + j], C[i*N + j]
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        // Parallelize over outer-most i-blocks to allocate work per thread
        #pragma omp for schedule(dynamic)
        for (int ii = 0; ii < N; ii += BI) {
            int iend = min(ii + BI, N);
            for (int kk = 0; kk < N; kk += BK) {
                int kend = min(kk + BK, N);
                for (int jj = 0; jj < N; jj += BJ) {
                    int jend = min(jj + BJ, N);
                    // Compute small block C[ii:iend, jj:jend] += A[ii:iend, kk:kend] * B[kk:kend, jj:jend]
                    for (int i = ii; i < iend; ++i) {
                        const double* Arow = A + i * N;
                        double* Crow = C + i * N;
                        for (int k = kk; k < kend; ++k) {
                            double a = Arow[k];
                            const double* Brow = B + k * N + jj;
                            int j = jj;
                            // vectorized inner loop: process 4 doubles per iteration (AVX2: __m256d)
                            __m256d va = _mm256_set1_pd(a);
                            for (; j + 4 <= jend; j += 4) {
                                __m256d vc = _mm256_loadu_pd(Crow + j);
                                __m256d vb = _mm256_loadu_pd(Brow + (j - jj));
                                vc = _mm256_fmadd_pd(va, vb, vc); // vc += va * vb
                                _mm256_storeu_pd(Crow + j, vc);
                            }
                            // tail
                            for (; j < jend; ++j) {
                                Crow[j] += a * Brow[j - jj];
                            }
                        }
                    }
                }
            }
        }
    } // omp parallel
}

int main(int argc, char** argv) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " N num_threads\n";
        return 1;
    }
    int N = atoi(argv[1]);
    int T = atoi(argv[2]);
    omp_set_num_threads(T);

    // Block sizes — good starting points, may tune per-machine
    const int BI = 64;  // block rows of C
    const int BK = 64;  // inner k-block
    const int BJ = 64;  // block cols of C

    // allocate aligned buffers
    size_t total = (size_t)N * (size_t)N;
    double *A = (double*) aligned_alloc(64, total * sizeof(double));
    double *B = (double*) aligned_alloc(64, total * sizeof(double));
    double *C = (double*) aligned_alloc(64, total * sizeof(double));
    if (!A || !B || !C) {
        cerr << "Allocation failed\n";
        return 1;
    }

    // reproducible RNG — but do first-touch initialization per-thread (parallel)
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> dist(0.0, 1.0);

    // First-touch init to improve NUMA locality: each thread initializes its chunk
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        // split rows among threads for initialization
        int row_start = (N * tid) / nth;
        int row_end = (N * (tid + 1)) / nth;
        // use local RNG seeded by tid for diversity but reproducible-ish
        std::mt19937_64 trng(12345 + tid);
        std::normal_distribution<double> tdist(0.0, 1.0);
        for (int i = row_start; i < row_end; ++i) {
            for (int j = 0; j < N; ++j) {
                A[i * N + j] = tdist(trng);
                B[i * N + j] = tdist(trng);
                C[i * N + j] = 0.0;
            }
        }
    }

    double t0 = omp_get_wtime();
    matmul_blocked_avx2(A, B, C, N, BI, BK, BJ);
    double t1 = omp_get_wtime();

    double elapsed = t1 - t0;
    cout << "N=" << N << " T=" << T << " time=" << elapsed << " seconds\n";

    // checksum
    double s = 0.0;
    for (size_t i = 0; i < total; ++i) s += C[i];
    cout << "checksum=" << s << "\n";

    free(A); free(B); free(C);
    return 0;
}
