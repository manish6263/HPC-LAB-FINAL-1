import pandas as pd
import matplotlib.pyplot as plt
import os

plt.style.use("seaborn-v0_8")
plt.rcParams["figure.figsize"] = (12, 7)
plt.rcParams["font.size"] = 14

PLOT_DIR = "plots"
os.makedirs(PLOT_DIR, exist_ok=True)

def save_plot(name):
    plt.savefig(os.path.join(PLOT_DIR, name), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Saved] plots/{name}")


# ============================================================
# 1) Scaling with Problem Size (Optimized)
# ============================================================

def plot_scaling_vs_size():
    df = pd.read_csv("results/results_with_gflops.csv")

    plt.figure()
    for t in sorted(df["P"].unique()):
        d = df[df["P"] == t].sort_values("N")
        plt.plot(d["N"], d["opt_gflops"], marker="o", label=f"{t} threads")

    plt.title("Scaling with Problem Size (Optimized)")
    plt.xlabel("Matrix Size (N)")
    plt.ylabel("GFLOPs")
    plt.grid(True)
    plt.legend()
    save_plot("scaling_vs_size.png")


# ============================================================
# 2) Scaling with Threads (Optimized)
# ============================================================

def plot_scaling_vs_threads():
    df = pd.read_csv("results/results_with_gflops.csv")

    # Choose a reference N (use max N = 2048 or 4096 if available)
    # Your dataset includes 512, 1024, 2048
    N_ref = df["N"].max()  # 2048
    d = df[df["N"] == N_ref].sort_values("P")

    plt.figure()
    plt.plot(d["P"], d["opt_gflops"], marker="o")
    plt.title(f"Scaling with Threads (Optimized, N={N_ref})")
    plt.xlabel("Thread Count")
    plt.ylabel("GFLOPs")
    plt.grid(True)
    save_plot("scaling_vs_threads.png")


# ============================================================
# 3) Speedup vs Problem Size
# ============================================================

def plot_speedup_vs_size():
    df = pd.read_csv("results/results.csv")

    plt.figure()
    for t in sorted(df["P"].unique()):
        d = df[df["P"] == t].sort_values("N")
        plt.plot(d["N"], d["speedup"], marker="o", label=f"{t} threads")

    plt.title("Speedup vs Problem Size")
    plt.xlabel("Matrix Size (N)")
    plt.ylabel("Speedup (baseline / optimized)")
    plt.grid(True)
    plt.legend()
    save_plot("speedup_vs_size.png")


# ============================================================
# 4) Speedup vs Thread Count
# ============================================================

def plot_speedup_vs_threads():
    df = pd.read_csv("results/results.csv")

    plt.figure()
    for N in sorted(df["N"].unique()):
        d = df[df["N"] == N].sort_values("P")
        plt.plot(d["P"], d["speedup"], marker="o", label=f"N={N}")

    plt.title("Speedup vs Thread Count")
    plt.xlabel("Threads")
    plt.ylabel("Speedup")
    plt.grid(True)
    plt.legend()
    save_plot("speedup_vs_threads.png")


# ============================================================
# MAIN
# ============================================================

def main():
    print("Generating assignment plots...")

    plot_scaling_vs_size()
    plot_scaling_vs_threads()
    plot_speedup_vs_size()
    plot_speedup_vs_threads()

    print("\nAll plots saved successfully!")


if __name__ == "__main__":
    main()