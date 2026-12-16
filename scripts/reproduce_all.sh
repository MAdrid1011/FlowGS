#!/usr/bin/env bash
set -euo pipefail
# Full 16-node (or 4-32 node) Jetson AGX Orin 10GbE reproduction script via torchrun.
# Invoke identically on every node rank r in [0, NNODES-1] with MASTER_ADDR set to rank 0.
NNODES="${NNODES:-16}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
DATA_ROOT="${FLOWGS_DATA_ROOT:-./data}"
PY="${FLOWGS_PYTHON:-python3}"
cd "$(dirname "$0")/.."
export FLOWGS_RESULTS_DIR="${FLOWGS_RESULTS_DIR:-results/distributed-v2}"

TORCHRUN_ARGS=(
  --nnodes="${NNODES}"
  --nproc_per_node=1
  --node_rank="${NODE_RANK}"
  --master_addr="${MASTER_ADDR}"
  --master_port="${MASTER_PORT}"
)

echo "=== [1/4] Full 6-Scene 138-View E2E (Default & Strict), Quality, Audits, K=16 Concurrent & 7-Step Self-Ablation (NNODES=${NNODES}, rank=${NODE_RANK}) ==="
torchrun "${TORCHRUN_ARGS[@]}" benchmarks/run_e2e_and_ablation.py \
  --data_root "${DATA_ROOT}" \
  --scenes bicycle garden stump treehill flowers drjohnson \
  --max_views 0 --M 128 --W 4 --trials 5 --concurrent_views 16 --audit \
  --out "${FLOWGS_RESULTS_DIR}/e2e_and_ablation.json"
torchrun "${TORCHRUN_ARGS[@]}" benchmarks/run_cluster_distributed.py \
  --data_root "${DATA_ROOT}" \
  --scenes bicycle garden stump treehill flowers drjohnson \
  --max_views 0 --M 128 --W 4 --trials 5 --strict_all_shards \
  --out "${FLOWGS_RESULTS_DIR}/e2e_strict.json"

echo "=== [2/4] Sensitivity (M, W, Offload [all views], Beta), Scale-N, Scale-BW & Resolution Scaling (HD-4K) ==="
torchrun "${TORCHRUN_ARGS[@]}" benchmarks/run_sens_and_scale.py \
  --data_root "${DATA_ROOT}" \
  --scenes bicycle garden drjohnson \
  --num_views 12 --trials 5 --mode all --bw_label "${BW_LABEL:-10}" \
  --out "${FLOWGS_RESULTS_DIR}/sens_and_scale.json"

echo "=== [3/4] 1x-8x Gaussian Density Stress Test (up to 49.1M) & Overhead Scaling ==="
torchrun "${TORCHRUN_ARGS[@]}" benchmarks/run_scale_gauss.py \
  --data_root "${DATA_ROOT}" --out "${FLOWGS_RESULTS_DIR}/scale_gauss.json"
torchrun "${TORCHRUN_ARGS[@]}" benchmarks/run_overhead_scaling.py \
  --data_root "${DATA_ROOT}" --out "${FLOWGS_RESULTS_DIR}/overhead_scaling.json"

if [ "${NODE_RANK}" -eq 0 ]; then
  echo "=== [4/4] Exporting Paper Summary CSVs ==="
  "$PY" benchmarks/export_golden_csvs.py --input "${FLOWGS_RESULTS_DIR}/e2e_and_ablation.json"
  "$PY" benchmarks/export_sens_scale_csvs.py
fi
echo "=== [DONE] Multi-node cluster reproduction complete! ==="
