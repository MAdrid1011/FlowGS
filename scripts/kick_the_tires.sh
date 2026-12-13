#!/usr/bin/env bash
set -euo pipefail
# Fast <3 min Artifact Evaluation (AE) kick-the-tires verification on 1 GPU (with or without external datasets):
# 1) Differential CUDA kernel parity vs official gsplat 1.5.3, associative merge (<1.2e-7),
#    O(1) bbox-clamp & [z_L, z_U] oblique depth-interval fallback, 256-bin quantile balance & offload parity.
# 2) Live 2-rank torchrun distributed + pipelined concurrent serving smoke test (uses bicycle if
#    $FLOWGS_DATA_ROOT/bicycle/point_cloud.ply exists, else self-contained --synthetic 3DGS cloud).
PY="${FLOWGS_PYTHON:-python3}"
DATA_ROOT="${FLOWGS_DATA_ROOT:-./data}"
cd "$(dirname "$0")/.."

echo "=== [AE Kick-the-Tires 1/3] CPU/Gloo Distributed Routing & Deduplication Regression Suite ==="
"$PY" tests/test_distributed_runtime.py -v

echo "=== [AE Kick-the-Tires 2/3] Differential CUDA Kernel Parity & Exactness Suite ==="
FLOWGS_DATA_ROOT="$DATA_ROOT" "$PY" tests/test_kernel_parity.py

if [ -f "$DATA_ROOT/bicycle/point_cloud.ply" ]; then
  echo "=== [AE Kick-the-Tires 3/3] Live 2-Rank torchrun Distributed + Concurrent Verification (bicycle) ==="
  torchrun --standalone --nproc_per_node=2 \
    benchmarks/run_cluster_distributed.py \
    --data_root "$DATA_ROOT" --scenes bicycle --max_views 2 --trials 2 --concurrent_views 2 \
    --out results/kick_the_tires.json
else
  echo "=== [AE Kick-the-Tires 3/3] Live 2-Rank torchrun Distributed + Concurrent Verification (--synthetic) ==="
  torchrun --standalone --nproc_per_node=2 \
    benchmarks/run_cluster_distributed.py \
    --synthetic --max_views 2 --trials 2 --concurrent_views 2 \
    --out results/kick_the_tires.json
fi
echo "=== [AE Kick-the-Tires] PASSED ==="
