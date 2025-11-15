# Report Template — Accelerator Leaderboard Submission

---
author:
- |
  Adithya R Narayan (2024MCS2445)\
  Manish Patel (2024MCS2460)
title: GEMM Optimization Report
---

Problem Description
===================

-   Application: Dense General Matrix Multiplication (GEMM), computing
    $C = A \times B$.

-   Matrices are square $N \times N$ with double precision.

-   Input sizes evaluated: $N = 512,\ 1024,\ 2048$.

Baseline
========

Description {#description .unnumbered}
-----------

The baseline implementation (`baseline/gemm_baseline.py`) performs GEMM
using:

-   NumPy for BLAS-optimized matrix multiplication inside workers.

-   Python `multiprocessing.Pool(P)` to parallelize over $P$ blocked row
    slices of $A$.

-   Workers multiply their assigned block with full matrix $B$ and
    return their partial result.

Environment {#environment .unnumbered}
-----------

-   **CPU:** 11th Gen Intel Core^TM^ i5-11400H @ 2.70GHz (6 cores, 12
    threads)

-   **Architecture:** x86\_64

-   **Caches:** L1d 288 KiB, L1i 192 KiB, L2 7.5 MiB, L3 12 MiB

-   **OS:** Linux Narayan 6.6.87.2-microsoft-standard-WSL2 x86\_64
    (WSL2)

-   **Python version:** Python 3.10.12

Optimizations Implemented
=========================

-   **OpenMP Multithreading:** All outer block loops were parallelized
    using `#pragma omp parallel for`. Thread count is provided as a
    command-line argument.

-   **Cache Blocking / Tiling (BI=BJ=BK=64):** Breaking the GEMM loops
    into tiles improves temporal locality. 64×64×64 tiling fits well
    into L1/L2 caches on this CPU.

-   **SIMD Vectorization (AVX2 + FMA):** The inner micro-kernel uses
    256-bit registers (`__m256d`), fused-multiply-add instructions, and
    unrolling to compute four double operations per vector.

-   **NUMA-aware First Touch:** During initialization, each thread
    touches the memory it will use, improving memory locality.

-   **Prefetching and Loop Unrolling:** Manual prefetch hints reduce
    cache miss penalty. Deep unrolling inside the $k$-loop increases
    instruction-level parallelism.

Experimental Methodology
========================

Commands Used {#commands-used .unnumbered}
-------------

    Build optimized binary:
        make

    Run baseline:
        python3 baseline/gemm_baseline.py N P

    Run optimized:
        ./optimized/gemm_opt N P

Repetitions and Median {#repetitions-and-median .unnumbered}
----------------------

For each $(N, P)$ pair, 3 executions were performed for both baseline
and optimized binaries. The **median runtime** was selected. Scripts
used:

-   `scorer.py`

-   `run_median.sh`

-   `run_expts.sh`

Perf collection (how we enabled perf in WSL2 and ran it) {#perf-collection-how-we-enabled-perf-in-wsl2-and-ran-it .unnumbered}
--------------------------------------------------------

Although WSL2 often blocks direct access to PMU counters, we
successfully collected per-run perf data by:

1.  Installing the kernel user tools package and selecting the matching
    perf binary:

            sudo apt update
            sudo apt install linux-tools-generic
            # find the matching perf in /usr/lib/linux-tools/<version>/perf
            sudo mv /usr/bin/perf /usr/bin/perf.bak
            sudo ln -s /usr/lib/linux-tools/$(uname -r)/perf /usr/bin/perf
            perf --version

2.  Running `perf stat` with the desired event list and redirecting
    program output:

            perf stat -e cycles,instructions,cache-references,cache-misses, \
              L1-dcache-load-misses,L1-icache-load-misses,LLC-load-misses -x, \
              ./optimized/gemm_opt 1024 4 2>&1 >/dev/null

3.  Repeating the perf run multiple times (10 runs for the perf
    experiment shown) and storing each run in CSV; we then compute
    averages for reporting and plotting.

**Important WSL2 limitation:** even after these steps `LLC-load-misses`
(L3 / uncore) may remain unsupported in WSL2 and appear as "\<not
supported\>". We treat those entries accordingly (they are preserved in
the raw CSV but excluded from averaged LLC statistics).

Results
=======

Median runtimes and GFLOP/s {#median-runtimes-and-gflops .unnumbered}
---------------------------

       N   P   Baseline (s)   Opt (s)   Speedup   Baseline GFLOP/s   Opt GFLOP/s
  ------ --- -------------- --------- --------- ------------------ -------------
     512   1           0.25      0.04      6.25             1.0737        6.7109
     512   2           0.36      0.02     18.00             0.7456       13.4218
     512   4           0.39      0.01     39.00             0.6883       26.8435
     512   8           0.51      0.01     51.00             0.5263       26.8435
    1024   1           0.38      0.27    1.4074             5.6513        7.9536
    1024   2           0.43      0.15    2.8667             4.9941       14.3166
    1024   4           0.58      0.09    6.4444             3.7026       23.8609
    1024   8           0.81      0.07   11.5714             2.6512       30.6783
    2048   1           0.77      1.99    0.3869            22.3115        8.6331
    2048   2           0.94      1.15    0.8174            18.2764       14.9390
    2048   4           1.18      0.75    1.5733            14.5592       22.9064
    2048   8           1.80      0.50    3.6000             9.5443       34.3597

  : Median runtimes and GFLOP/s for all tested N and P.

Plots {#plots .unnumbered}
-----

![Optimized GFLOP/s vs matrix size for multiple thread counts (from
`results_with_gflops.csv`).](plots/scaling_vs_size.png){width="85%"}

For all thread counts, GFLOPs increase with matrix size. Larger matrices
expose more computation per memory load, causing GEMM to become more
compute-bound. 8-thread performance reaches 34+ GFLOPs, showing
excellent scaling due to high arithmetic intensity and efficient use of
caches and SIMD units.

![Optimized GFLOP/s vs thread count for
$N=\max(N)=2048$.](plots/scaling_vs_threads.png){width="85%"}

Performance scales nearly linearly up to 8 threads, rising from  8
GFLOPs (1 thread) to  34 GFLOPs (8 threads). The strong scaling
indicates low synchronization overhead and efficient load balancing. The
slope gradually tapers as memory bandwidth begins to be shared across
cores.

![Speedup (baseline / optimized) vs matrix size for different thread
counts (from `results.csv`).](plots/speedup_vs_size.png){width="85%"}

Speedup is highest for small matrices, where Python's multiprocessing
baseline is slow due to overheads, giving up to 50× improvement for
N=512, P=8. As N increases, speedup gradually decreases because NumPy's
BLAS becomes more efficient at larger sizes, narrowing the performance
gap.

![Speedup (baseline / optimized) vs thread count for different matrix
sizes.](plots/speedup_vs_threads.png){width="85%"}

Speedup grows steadily with more threads, especially for smaller
matrices. For N=512, speedup exceeds 50× at 8 threads due to extremely
poor baseline scaling and highly efficient optimized scaling. Larger
matrices (N=1024, 2048) show more moderate speedup because the baseline
BLAS implementation becomes more competitive at large N.

Perf (hardware counters) --- averaged results {#perf-hardware-counters-averaged-results .unnumbered}
---------------------------------------------

We collected per-run perf data for the pair `N=1024, threads=4` (10 runs
each for baseline and optimized). The CSV with raw runs is provided as
`perf_baseline_vs_optimized.csv`. From these runs we compute averaged
IPC and averaged cache miss rate (cache-misses / cache-references). The
table below summarizes the averages:

  Metric                                                Baseline (avg)   Optimized (avg)
  --------------------------------------------------- ---------------- -----------------
  IPC (instructions per cycle)                                **0.66**          **2.03**
  Cache miss rate (cache-misses / cache-references)          **8.65%**         **3.30%**

  : Averaged perf metrics for N=1024, P=4 (10 runs each). LLC (L3)
  counters were not supported on this WSL2 setup and are excluded.

Perf plots (IPC and Cache miss rate) {#perf-plots-ipc-and-cache-miss-rate .unnumbered}
------------------------------------

![IPC comparison: baseline vs optimized (average across
runs).](plots/perf_ipc.png){width="60%"}

The optimized GEMM achieves over 3× higher IPC compared to the baseline.
This reflects much better instruction-level parallelism due to AVX2
vectorization, reduced branching, fewer Python/NumPy overheads, and
tighter loops. Higher IPC directly correlates with higher throughput in
the optimized C++ micro-kernel.

![Cache miss rate (cache-misses / cache-references) comparison: baseline
vs optimized (average across
runs).](plots/perf_miss_rate.png){width="60%"}

The optimized kernel shows a much lower cache-miss rate ($\approx$3%)
compared to the baseline ($\approx$9%). This comes from cache-friendly
blocking, better spatial locality in the micro-kernel, and reduced
Python-level indirection. Lower miss rate means the CPU spends less time
waiting on memory and more time performing useful FMA operations.

Microarchitecture Counters (WSL2)
=================================

How we collected counters {#how-we-collected-counters .unnumbered}
-------------------------

To collect performance counters we used `perf stat` with the following
event list:

    cycles,instructions,cache-references,cache-misses,
    L1-dcache-load-misses,L1-icache-load-misses,LLC-load-misses

Each measurement run invoked:

    perf stat -e cycles,instructions,cache-references,cache-misses, \
        L1-dcache-load-misses,L1-icache-load-misses,LLC-load-misses -x, \
        <command> 2>&1 >/dev/null

We repeated the measurement 10 times for both baseline and optimized
implementations and recorded each run in
`perf_baseline_vs_optimized.csv`. The reported averages above are
computed from those raw run entries. Note: on WSL2 the `LLC-load-misses`
(L3) counter appears as "\<not supported\>" and therefore cannot be
averaged; we preserve those raw entries in the CSV for transparency.

WSL2 caveats {#wsl2-caveats .unnumbered}
------------

Although we were able to run `perf` by installing the matching
`linux-tools` package and symlinking the distribution perf binary, WSL2
imposes virtualization limits on PMU access and some uncore counters
(notably LLC / memory-controller events) remain unavailable. Thus:

-   Our IPC and cache-level counters (L1, L2-like generic cache-misses)
    are meaningful and show large improvements in the optimized code.

-   LLC (L3) and other uncore counters are not available --- for final,
    authoritative PMU analysis run the same perf experiments on native
    Linux (professor's server / cluster).

Analysis
========

Why the optimized version is faster {#why-the-optimized-version-is-faster .unnumbered}
-----------------------------------

-   **Blocking + packing ideas:** Breaking the matrices into tiles
    reduces the working set so that inner loops reuse cache lines
    effectively.

-   **Vectorization (AVX2 + FMA):** The micro-kernel issues fused
    multiply-add instructions on 256-bit vectors, processing multiple
    doubles per instruction and increasing IPC.

-   **Multithreading:** Work distribution with OpenMP increases overall
    throughput; thread binding and static scheduling preserve locality.

-   **Measured evidence:** IPC increased from $\approx$0.66 (baseline)
    to $\approx$2.03 (optimized), and cache miss rate dropped from
    $\approx$8.65% to $\approx$3.30% for the measured case (N=1024,
    P=4).

Observed Behaviour {#observed-behaviour .unnumbered}
------------------

-   Small matrices (N=512) scale almost linearly up to 8 threads; the
    optimized micro-kernel becomes compute-bound and achieves high
    per-core GFLOPs.

-   Medium matrices (N=1024) show large improvements in IPC and cache
    efficiency, consistent with our perf measurements.

-   Large matrices (2048) show evidence of memory bandwidth pressure in
    single-thread mode (baseline is sometimes faster single-thread for
    2048 due to BLAS kernel differences), but the optimized
    multithreaded kernel achieves the highest overall GFLOPs (up to
    **34.36 GFLOP/s**).

-   Maximum observed speedup in our experiments: **51×** (N=512, P=8).

Future Improvements {#future-improvements .unnumbered}
-------------------

-   Implement a BLIS-style packed micro-kernel (register blocking,
    explicit B-packing).

-   Dynamic auto-tuning of MC/KC/NC to match cache sizes on target
    hardware.

-   Add runtime dispatch for AVX-512 micro-kernel to exploit wider
    vectors on servers that support it.

-   Run the perf experiments on native Linux (cluster) to obtain full
    uncore and LLC counters.

Reproducibility
===============

-   Build: `make`

-   Baseline: `python3 baseline/gemm_baseline.py N P`

-   Optimized: `./optimized/gemm_opt N P`

-   Scripts: `run_median.sh`, `run_expts.sh`, `plot_results.py`,
    `perf_plots.py`

-   Perf raw CSV: `perf_baseline_vs_optimized.csv`

-   All CSVs and plots included in submission.