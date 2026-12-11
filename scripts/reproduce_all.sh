#!/usr/bin/env bash
set -euo pipefail
# Full 6-scene (all 138 official test views) paper reproduction script for HPDC Artifact Evaluation
PY="${FLOWGS_PYTHON:-python3}"
DATA_ROOT="${FLOWGS_DATA_ROOT:-./data}"
cd "$(dirname "$0")/.."

echo "=== [1/3] Full E2E, Quality, Breakdown, Ablation & Deep-Dive (6 scenes, 138 views) ==="
"$PY" benchmarks/run_e2e_and_ablation.py \
  --data_root "$DATA_ROOT" \
  --scenes bicycle garden stump treehill flowers drjohnson \
  --max_views 0 \
  --out results/e2e_and_ablation.json

echo "=== [2/3] Full Sensitivity & Scalability Sweeps (M, W, Offload, Beta, N, BW, Res) ==="
"$PY" benchmarks/run_sens_and_scale.py \
  --data_root "$DATA_ROOT" \
  --scenes bicycle garden drjohnson \
  --num_views 8 \
  --out results/sens_and_scale.json

echo "=== [3/3] Generating Paper Figures (Fig. 8 - Fig. 13) ==="
"$PY" benchmarks/plot_figures.py

echo "=== [DONE] All raw JSON artifacts and paper figures generated! ==="
