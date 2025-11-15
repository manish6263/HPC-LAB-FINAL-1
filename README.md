# GEMM Optimization — Final HPC Lab Project

**Authors:**

- **Adithya R Narayan (2024MCS2445)**
- **Manish Patel (2024MCS2460)**

This project implements a high-performance version of **GEMM (General Matrix Multiplication)** and compares it with the provided Python/NumPy baseline.  
The work focuses on architecture-level optimizations: multithreading, cache blocking, SIMD vectorization, packed micro-kernels, and performance counter analysis.

---

## 📁 Directory Structure

```
.
├── baseline/
│   └── gemm_baseline.py
├── optimized/
│   ├── cpp/
│   │   └── gemm_opt.cpp        # optimized C++ GEMM
│   └── gemm_opt                # compiled binary
├── results/
│   ├── results.csv
│   ├── results_with_gflops.csv
│   └── perf_baseline_vs_optimized.csv
├── plots/
│   ├── scaling_vs_size.png
│   ├── scaling_vs_threads.png
│   ├── speedup_vs_size.png
│   ├── speedup_vs_threads.png
│   ├── perf_ipc.png
│   └── perf_miss_rate.png
├── run.sh
├── run_expts.sh
├── run_median.sh
├── measure_perf.sh
├── plot_results.py
├── perf_plots.py
├── Makefile
├── scorer.py
└── report.md / report.pdf
```

---

## 🚀 1. Building the Optimized GEMM

Compile using Makefile:

```bash
make
```

This produces:

```
optimized/gemm_opt
```

Uses flags:

- `-O3`
- `-march=native`
- `-mavx2` (AVX-512 auto-used if supported)
- `-fopenmp`

---

## ▶️ 2. Running the Baseline and Optimized Versions

### Baseline (Python/NumPy multiprocessing)

```bash
python3 baseline/gemm_baseline.py N P
```

### Optimized C++ GEMM

```bash
./optimized/gemm_opt N P
```

### Via run.sh (used for evaluation)

```bash
./run.sh baseline N P
./run.sh optimized N P
```

Examples:

```bash
./run.sh baseline 1024 4
./run.sh optimized 2048 8
```

---

## 📊 3. Running All Experiments

### (A) Collect median runtimes + speedup

```bash
./run_expts.sh
./run_median.sh 3 "<command>"
```

Outputs:

- `results/results.csv`
- `results/results_with_gflops.csv`

### (B) Generate all plots

```bash
python3 plot_results.py
python3 perf_plots.py
```

Plots stored in `plots/`.

---

## 🧪 4. Performance Counters (perf) — WSL2 Fix Included

Because WSL2 blocks PMU access, we enabled perf using:

```bash
sudo apt update
sudo apt install linux-tools-generic

sudo mv /usr/bin/perf /usr/bin/perf.bak
sudo ln -s /usr/lib/linux-tools/$(uname -r)/perf /usr/bin/perf
```

### Run perf on GEMM

```bash
perf stat -e cycles,instructions,cache-references,cache-misses,L1-dcache-load-misses,L1-icache-load-misses,LLC-load-misses -x, ./optimized/gemm_opt 1024 4 2>&1 >/dev/null
```

We performed **10 runs each** for baseline and optimized and stored results in:

```
results/perf_baseline_vs_optimized.csv
```

**Note:**  
`LLC-load-misses` is unsupported in WSL2 → marked as `<not supported>`.

---

## 📈 5. Plot Descriptions

### Performance Scaling
- **scaling_vs_size.png** — GFLOPs vs matrix size  
- **scaling_vs_threads.png** — GFLOPs vs thread count

### Speedup Behaviour
- **speedup_vs_size.png** — speedup across sizes  
- **speedup_vs_threads.png** — speedup across threads

### Microarchitecture Metrics
- **perf_ipc.png** — average IPC baseline vs optimized  
- **perf_miss_rate.png** — cache miss rate comparison  

---

## 🧠 6. Major Optimizations Implemented

- OpenMP multithreading  
- Cache blocking / tiling (MC, KC, NC)  
- Packed micro-kernel  
- AVX2 / AVX-512 vectorized micro-kernel  
- FMA usage  
- Loop unrolling  
- NUMA-aware first-touch initialization  
- `aligned_alloc` + 64B aligned buffers  

---

## ✔️ 7. Reproducibility

Everything required is included.

### Scripts
- `run.sh`
- `run_expts.sh`
- `measure_perf.sh`
- `run_median.sh`
- `plot_results.py`
- `perf_plots.py`

### Data Files
- all CSVs in `results/`
- all plots in `plots/`

### Build

```bash
make clean
make
```

---

## 📚 8. Report

Full analysis, IPC studies, cache-miss behaviour, and methodology are provided in:

```
report.md   (or report.pdf)
```

---
