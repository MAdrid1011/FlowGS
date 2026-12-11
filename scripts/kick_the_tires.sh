#!/usr/bin/env bash
set -euo pipefail
# Fast <3 min Artifact Evaluation (AE) kick-the-tires smoke test on 1 scene (4 official test views)
PY="${FLOWGS_PYTHON:-python3}"
DATA_ROOT="${FLOWGS_DATA_ROOT:-./data}"
cd "$(dirname "$0")/.."

echo "=== [AE Kick-the-Tires] FlowGS Quick Verification (bicycle, 4 views) ==="
"$PY" benchmarks/run_e2e_and_ablation.py \
  --data_root "$DATA_ROOT" \
  --scenes bicycle \
  --max_views 4 \
  --out results/kick_the_tires.json
echo "=== [AE Kick-the-Tires] PASSED: results/kick_the_tires.json ==="
