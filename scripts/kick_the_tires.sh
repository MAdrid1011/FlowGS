#!/usr/bin/env bash
set -euo pipefail
# Fast <3 min Artifact Evaluation (AE) kick-the-tires verification on 1 Jetson AGX Orin node:
# 1) Differential CUDA kernel parity vs official gsplat 1.5.3, associative merge (<1.2e-7),
#    global 256-bin depth quantile balance, and helper (0,1) offload parity (>70 dB).
# 2) Live 2-rank torchrun distributed smoke test on bicycle (2 views) verifying real dual-stream
#    non-blocking All-to-All splat/patch exchange, 1-bit dedup, hidden Stage-0 sync & PSNR/SSIM.
PY="${FLOWGS_PYTHON:-python3}"
DATA_ROOT="${FLOWGS_DATA_ROOT:-./data}"
cd "$(dirname "$0")/.."

echo "=== [AE Kick-the-Tires 1/2] Differential CUDA Kernel Parity & Exactness Suite ==="
FLOWGS_DATA_ROOT="$DATA_ROOT" "$PY" tests/test_kernel_parity.py

echo "=== [AE Kick-the-Tires 2/2] Live 2-Rank torchrun Distributed Verification (bicycle, 2 views) ==="
torchrun --standalone --nproc_per_node=2 \
  benchmarks/run_cluster_distributed.py \
  --data_root "$DATA_ROOT" \
  --scenes bicycle \
  --max_views 2 \
  --trials 2 \
  --out results/kick_the_tires.json
echo "=== [AE Kick-the-Tires] PASSED ==="
