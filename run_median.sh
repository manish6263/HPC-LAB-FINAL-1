#!/usr/bin/env bash
set -euo pipefail
if [ $# -lt 2 ]; then
  echo "Usage: $0 reps \"command\""
  echo "Example: $0 3 \"./optimized/gemm_opt 1024 4\""
  exit 1
fi

REPS=$1
shift
CMD="$*"
tmpfile=$(mktemp /tmp/runmedian.XXXXXX)
trap 'rm -f "$tmpfile"' EXIT

for i in $(seq 1 $REPS); do
  t=$( { time -p bash -c "$CMD" 1>/dev/null; } 2>&1 | awk '/real/ {print $2}' )
  if [ -z "$t" ]; then
    t=$(bash -c "$CMD" | grep -oP 'time=\K[0-9\.]+' || true)
  fi
  if [ -z "$t" ]; then
    echo "ERROR: could not parse time"
    exit 1
  fi
  echo "$t" >> "$tmpfile"
done

python3 -c "
import statistics
vals = [float(x.strip()) for x in open('$tmpfile')]
print(f'{statistics.median(vals):.6f}')
"
