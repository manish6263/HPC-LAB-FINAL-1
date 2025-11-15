OUTDIR="results"
mkdir -p $OUTDIR

BASE_BIN="python3 baseline/gemm_baseline.py"
OPT_BIN="optimized/gemm_opt"

if [ ! -x "$OPT_BIN" ]; then
    echo "Optimized binary not found. Run 'make' first."
    exit 1
fi



echo ""
echo "========================================="
echo " Section 5: PERF (baseline vs optimized)"
echo "========================================="

PERF_CSV="$OUTDIR/perf_baseline_vs_optimized.csv"
echo "type,run_id,N,threads,cycles,instructions,ipc,cache_refs,cache_misses,l1_misses,l1i_misses,llc_misses" > $PERF_CSV

PN=1024
PT=4
RUNS=10

run_perf_once() {
    local CMD=$1
    perf stat \
        -e cycles,instructions,cache-references,cache-misses,\
L1-dcache-load-misses,L1-icache-load-misses,LLC-load-misses \
        -x, \
        $CMD 2>&1 >/dev/null
}

echo ">>> PERF baseline (N=$PN, T=$PT) ..."
for r in $(seq 1 $RUNS); do
    echo "  baseline run $r/$RUNS"
    OUT=$(run_perf_once "$BASE_BIN $PN $PT")

    cyc=$(echo "$OUT" | awk -F',' '/cycles/ {print $1}')
    inst=$(echo "$OUT" | awk -F',' '/instructions/ {print $1}')
    cref=$(echo "$OUT" | awk -F',' '/cache-references/ {print $1}')
    cmis=$(echo "$OUT" | awk -F',' '/cache-misses/ {print $1}')
    l1=$(echo "$OUT" | awk -F',' '/L1-dcache-load-misses/ {print $1}')
    l1i=$(echo "$OUT" | awk -F',' '/L1-icache-load-misses/ {print $1}')
    llc=$(echo "$OUT" | awk -F',' '/LLC-load-misses/ {print $1}')

    # ipc = instructions / cycles
    ipc=$(python3 - <<EOF
cy=float("$cyc") if "$cyc"!="<not supported>" else 0
ins=float("$inst") if "$inst"!="<not supported>" else 0
print(ins/cy if cy>0 else 0)
EOF
)

    echo "baseline,$r,$PN,$PT,$cyc,$inst,$ipc,$cref,$cmis,$l1,$l1i,$llc" >> $PERF_CSV
done


echo ">>> PERF optimized (N=$PN, T=$PT) ..."
for r in $(seq 1 $RUNS); do
    echo "  optimized run $r/$RUNS"
    OUT=$(run_perf_once "$OPT_BIN $PN $PT")

    cyc=$(echo "$OUT" | awk -F',' '/cycles/ {print $1}')
    inst=$(echo "$OUT" | awk -F',' '/instructions/ {print $1}')
    cref=$(echo "$OUT" | awk -F',' '/cache-references/ {print $1}')
    cmis=$(echo "$OUT" | awk -F',' '/cache-misses/ {print $1}')
    l1=$(echo "$OUT" | awk -F',' '/L1-dcache-load-misses/ {print $1}')
    l1i=$(echo "$OUT" | awk -F',' '/L1-icache-load-misses/ {print $1}')
    llc=$(echo "$OUT" | awk -F',' '/LLC-load-misses/ {print $1}')

    ipc=$(python3 - <<EOF
cy=float("$cyc") if "$cyc"!="<not supported>" else 0
ins=float("$inst") if "$inst"!="<not supported>" else 0
print(ins/cy if cy>0 else 0)
EOF
)

    echo "optimized,$r,$PN,$PT,$cyc,$inst,$ipc,$cref,$cmis,$l1,$l1i,$llc" >> $PERF_CSV
done

echo "[PERF] All raw perf runs stored in $PERF_CSV"