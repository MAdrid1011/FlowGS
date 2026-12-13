#!/usr/bin/env bash
set -euo pipefail
# Fast <3 min Artifact Evaluation (AE) kick-the-tires verification on 1 Jetson AGX Orin node:
# Launches a live 2-rank torchrun distributed smoke test on bicycle (2 views), verifying real
# CUDA pre-blending, dual-stream non-blocking All-to-All splat/patch exchange, 1-bit dedup,
# Stage-0 hidden sync, 1-hop 2 KB FP16 associative merge, and full-frame PSNR/SSIM parity.
DATA_ROOT="${FLOWGS_DATA_ROOT:-./data}"
cd "$(dirname "$0")/.."

echo "=== [AE Kick-the-Tires] Live 2-Rank torchrun Distributed Verification (bicycle, 2 views) ==="
torchrun --standalone --nproc_per_node=2 \
  benchmarks/run_cluster_distributed.py \
  --data_root "$DATA_ROOT" \
  --scenes bicycle \
  --max_views 2 \
  --trials 2 \
  --out results/kick_the_tires.json
echo "=== [AE Kick-the-Tires] PASSED: results/kick_the_tires.json ==="
