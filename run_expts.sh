#!/usr/bin/env bash
set -euo pipefail

mkdir -p results            # ensure results folder exists
OUT=results/results.csv
echo "N,P,baseline_med,opt_med,speedup" > "$OUT"

# Edit these to choose the grid:
Ns="512 1024 2048"
Ps="1 2 4 8"
REPS=3

for N in $Ns; do
  for P in $Ps; do
    echo "=== N=$N P=$P ==="
    # baseline command (use the same command string you used earlier)
    BASE_CMD="python3 baseline/gemm_baseline.py $N $P"
    OPT_CMD="./optimized/gemm_opt $N $P"

    echo "Running baseline median..."
    base_med=$(./run_median.sh $REPS "$BASE_CMD")
    echo "Baseline median = $base_med"

    echo "Running optimized median..."
    opt_med=$(./run_median.sh $REPS "$OPT_CMD")
    echo "Optimized median = $opt_med"

    # compute speedup in Python for robust float handling
    speed=$(python3 - <<PY
b=float("$base_med")
o=float("$opt_med")
print(b/o if o>0 else 0.0)
PY
)

    echo "$N,$P,$base_med,$opt_med,$speed" >> "$OUT"
    echo "Wrote: $N,$P,$base_med,$opt_med,$speed"
  done
done

echo "Done. results in $OUT"
