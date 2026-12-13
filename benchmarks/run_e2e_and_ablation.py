#!/usr/bin/env python3
"""
FlowGS Multi-Node End-to-End Performance, Quality, and Decoupled Ablation Driver.

Launches via `torchrun` across N Ethernet-connected GPUs (e.g., 16-node Jetson AGX Orin 10GbE):
  torchrun --nnodes=16 --nproc_per_node=1 --node_rank=$RANK \
           --master_addr=$MASTER_IP --master_port=29500 \
           benchmarks/run_e2e_and_ablation.py --data_root $FLOWGS_DATA_ROOT

Evaluates all 6 scenes (all 138 official test views) across:
  - Baselines: Single-Orin FP32, Grendel-GS (Hist-2D & current-view Count-2D), RetinaGS (boundary
    replication + per-ray AABB spatial indicator), Fine-Grained LPT
  - Clean 4-step self-ablation: Base (interleaved KD-Tree pure splat) -> +Hybrid -> +Pipe -> FlowGS
  - Controlled ablations: W=4 synchronous (m1_pipe_sync), Skip-only (m2_skip), transmittance-off
    beta=1.0 (m2_beta1), and Splat-Agnostic (m2_agnostic)
  - Audits: FP32-vs-FP16 patch precision, helper (0,1) offload continuation vs. local continuation,
    and Eq. (3) over-selection accounting.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from benchmarks.run_cluster_distributed import main as _run_distributed_main


def main():
    # Enable full ablation & audit suite by default when invoked via run_e2e_and_ablation.py
    if "--ablation" not in sys.argv:
        sys.argv.append("--ablation")
    if "--audit" not in sys.argv:
        sys.argv.append("--audit")
    if "--out" not in sys.argv:
        sys.argv.extend(["--out", "results/e2e_and_ablation.json"])
    _run_distributed_main()


if __name__ == "__main__":
    main()
