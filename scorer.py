#!/usr/bin/env python3
import argparse
import subprocess
import time
import statistics

parser = argparse.ArgumentParser()
parser.add_argument('--baseline', required=True, help='Command to run baseline (e.g. "python3 baseline/gemm_baseline.py 1024 4")')
parser.add_argument('--optimized', required=True, help='Command to run optimized (e.g. "./optimized/gemm_opt 1024 4")')
parser.add_argument('--reps', type=int, default=3)
args = parser.parse_args()

def run_cmd(cmd):
    t0 = time.time()
    proc = subprocess.run(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    t1 = time.time()
    if proc.returncode != 0:
        print('Command failed:', cmd)
        print('stdout:', proc.stdout)
        print('stderr:', proc.stderr)
        raise SystemExit(1)
    return t1-t0, proc.stdout

print('Running baseline: ', args.baseline)
base_times = []
for i in range(args.reps):
    t, out = run_cmd(args.baseline)
    print(f'Run {i+1} baseline output:\n{out}')
    base_times.append(t)
base_med = statistics.median(base_times)

print('Running optimized: ', args.optimized)
opt_times = []
for i in range(args.reps):
    t, out = run_cmd(args.optimized)
    print(f'Run {i+1} optimized output:\n{out}')
    opt_times.append(t)
opt_med = statistics.median(opt_times)

speedup = base_med / opt_med if opt_med>0 else float('inf')
print(f'\nMedian baseline: {base_med:.6f}s, median optimized: {opt_med:.6f}s, speedup: {speedup:.3f}x')
