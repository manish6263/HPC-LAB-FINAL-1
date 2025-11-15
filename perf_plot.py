import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

plt.style.use("seaborn-v0_8")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 14

RESULT_DIR = "results"
PLOT_DIR = "plots"

os.makedirs(PLOT_DIR, exist_ok=True)


def save_plot(name):
    path = os.path.join(PLOT_DIR, name)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Saved] {path}")
    

def plot_perf(csv_file):
    import numpy as np

    df = pd.read_csv(csv_file)
    print(f"[Plot] Perf counters (simplified) from {csv_file}")

    # Compute averages for baseline & optimized
    def safe_mean(col):
        vals = []
        for v in col:
            if isinstance(v, str) and "<not" in v:
                continue
            vals.append(float(v))
        return np.mean(vals) if vals else 0

    groups = df.groupby("type")

    ipc_vals = groups["ipc"].mean()

    baseline = groups.get_group("baseline")
    optimized = groups.get_group("optimized")

    # Miss rate = misses / (cache_refs)
    def miss_rate(misses, refs):
        m = []
        for a, b in zip(misses, refs):
            if "<not" in str(a) or "<not" in str(b):
                continue
            m.append(float(a) / float(b))
        return np.mean(m) if m else 0

    baseline_mr = miss_rate(baseline["cache_misses"], baseline["cache_refs"])
    optimized_mr = miss_rate(optimized["cache_misses"], optimized["cache_refs"])

    # ------------------------
    # 1. IPC Comparison
    # ------------------------
    plt.figure()
    plt.bar(["baseline", "optimized"], [ipc_vals["baseline"], ipc_vals["optimized"]],
            color=["gray", "steelblue"])
    plt.ylabel("IPC (avg over runs)")
    plt.title("IPC Comparison: Baseline vs Optimized")
    plt.grid(axis="y")
    save_plot("perf_ipc.png")

    # ------------------------
    # 2. Cache Miss Rate Comparison
    # ------------------------
    plt.figure()
    plt.bar(["baseline", "optimized"], [baseline_mr, optimized_mr],
            color=["orange", "green"])
    plt.ylabel("Cache Miss Rate (misses / cache references)")
    plt.title("Cache Miss Rate: Baseline vs Optimized")
    plt.grid(axis="y")
    save_plot("perf_miss_rate.png")

def main():
    csv_file = os.path.join(RESULT_DIR, "perf_baseline_vs_optimized.csv")
    plot_perf(csv_file)

if __name__ == "__main__":
    main()