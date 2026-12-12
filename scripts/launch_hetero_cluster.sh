#!/usr/bin/env bash
set -euo pipefail
# Generic launcher for deploying FlowGS across arbitrary N heterogeneous Linux/CUDA hosts
# (mixed ARM64 / x86_64, mixed CUDA compute capabilities, arbitrary Ethernet topology).
#
# Example:
#   PEERS="192.168.1.10:29600,192.168.1.11:29600,192.168.1.12:29600" \
#   SSH_HOSTS="user@192.168.1.10,user@192.168.1.11,user@192.168.1.12" \
#   FLOWGS_DATA_ROOT=/path/to/3dgs_scenes \
#   bash scripts/launch_hetero_cluster.sh

PEERS="${PEERS:?Set PEERS=ip0:port0,ip1:port1,...}"
SSH_HOSTS="${SSH_HOSTS:?Set SSH_HOSTS=host0,host1,... matching PEERS order}"
DATA_ROOT="${FLOWGS_DATA_ROOT:-./data}"
SCENES="${SCENES:-bicycle garden}"
VIEWS="${VIEWS:-2}"
SCALES="${SCALES:-1.0 0.1}"
RANK0_PY="${RANK0_PY:-python3}"
WORKER_PY="${WORKER_PY:-python3}"
OUT_JSON="${OUT_JSON:-results/multinode_cluster_validation.json}"

IFS=',' read -ra HOST_ARR <<< "$SSH_HOSTS"
N="${#HOST_ARR[@]}"
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORKER_SCRIPT="${SCRIPT_DIR}/benchmarks/validate_multinode_cluster.py"

echo "=== [FlowGS Heterogeneous Deploy] Launching N=${N} peers ==="
PIDS=()
for ((r=1; r<N; r++)); do
  H="${HOST_ARR[$r]}"
  echo "  -> Staging & starting worker rank ${r} on ${H}"
  scp -q "${WORKER_SCRIPT}" "${H}:/tmp/flowgs_hetero_worker.py"
  ssh "${H}" "${WORKER_PY} /tmp/flowgs_hetero_worker.py --rank ${r} --peers ${PEERS}" &
  PIDS+=($!)
done

sleep 1
echo "  -> Starting coordinator rank 0 on ${HOST_ARR[0]}"
"${RANK0_PY}" "${WORKER_SCRIPT}" \
  --rank 0 \
  --peers "${PEERS}" \
  --data_root "${DATA_ROOT}" \
  --scenes ${SCENES} \
  --views_per_scene "${VIEWS}" \
  --payload_scales ${SCALES} \
  --out "${OUT_JSON}"

for pid in "${PIDS[@]}"; do
  wait "${pid}" || true
done
echo "=== [FlowGS Heterogeneous Deploy] Completed -> ${OUT_JSON} ==="
