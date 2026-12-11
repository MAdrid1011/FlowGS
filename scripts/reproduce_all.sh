#!/usr/bin/env bash
set -euo pipefail
# Full 6-scene (all 138 official test views) paper reproduction script for HPDC Artifact Evaluation
PY="${FLOWGS_PYTHON:-python3}"
DATA_ROOT="${FLOWGS_DATA_ROOT:-./data}"
cd "$(dirname "$0")/.."

echo "=== [1/4] Full E2E, Quality, Breakdown, Ablation & Audits (6 scenes, 138 views) ==="
"$PY" benchmarks/run_e2e_and_ablation.py \
  --data_root "$DATA_ROOT" \
  --scenes bicycle garden stump treehill flowers drjohnson \
  --max_views 0 \
  --out results/e2e_and_ablation.json

echo "=== [2/4] Full Sensitivity & Scalability Sweeps (M, W, Offload [all views], Beta, N, BW, Res) ==="
"$PY" benchmarks/run_sens_and_scale.py \
  --data_root "$DATA_ROOT" \
  --scenes bicycle garden drjohnson \
  --num_views 12 \
  --out results/sens_and_scale.json

echo "=== [3/4] 1x-8x Gaussian-Count Scaling (up to 49.1M Gaussians) & Overhead Scaling ==="
"$PY" benchmarks/run_scale_gauss.py --data_root "$DATA_ROOT" --out results/scale_gauss.json
"$PY" benchmarks/run_overhead_scaling.py --data_root "$DATA_ROOT" --out results/overhead_scaling.json

echo "=== [4/4] Exporting Paper Summary CSVs ==="
"$PY" benchmarks/export_golden_csvs.py
"$PY" benchmarks/export_sens_scale_csvs.py

echo "=== [DONE] All raw JSON artifacts and paper CSV summaries generated! ==="
