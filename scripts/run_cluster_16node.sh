#!/usr/bin/env bash
set -euo pipefail
# Full 16-node Jetson AGX Orin 64GB (10GbE) distributed launcher via torchrun.
# Invoke identically on every node rank r in [0, NNODES-1] with MASTER_ADDR set to rank 0.
NNODES="${NNODES:-16}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
DATA_ROOT="${FLOWGS_DATA_ROOT:-./data}"
cd "$(dirname "$0")/.."

echo "=== [FlowGS Distributed Cluster] rank=${NODE_RANK}/${NNODES} master=${MASTER_ADDR}:${MASTER_PORT} ==="
torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node=1 \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  benchmarks/run_cluster_distributed.py \
  --data_root "${DATA_ROOT}" \
  --scenes bicycle garden stump treehill flowers drjohnson \
  --max_views 0 \
  --M 128 --W 4 --trials 5 \
  --out results/cluster_distributed.json
