#!/usr/bin/env bash
# Package submission: creates a tarball with code + metadata
set -euo pipefail
TEAM=${1:-team_unknown}
OUTPUT=submit_${TEAM}_$(date +%Y%m%d_%H%M%S).tar.gz

#remove previous tgz
rm *${TEAM}*gz
# required files
tar -czf ${OUTPUT} baseline optimized plots results leaderboard Makefile measure_perf.sh perf_plot.py plot_results.py README.md report_template.md report.md report.pdf run_expts.sh run_median.sh run.sh scorer.py submit.sh


echo "Created submission package: ${OUTPUT}"


echo "Please upload ${OUTPUT} in Moodle "
