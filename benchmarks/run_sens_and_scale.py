#!/usr/bin/env python3
"""
FlowGS Multi-Node Sensitivity & Scalability Evaluation Driver (Figs. 13-17).

Launches via `torchrun` across N Ethernet-connected GPUs (sweep N in {4, 8, 16, 32} via `--nnodes`,
and network rate in {5, 10, 25, 40} GbE via `tc` rate shaping or switch port configuration):
  torchrun --nnodes=16 --nproc_per_node=1 --node_rank=$RANK \
           --master_addr=$MASTER_IP --master_port=29500 \
           benchmarks/run_sens_and_scale.py --data_root $FLOWGS_DATA_ROOT

Sweeps real distributed execution across:
  - Micro-shard granularity M in {16, 64, 128, 256, 512}
  - Depth-stage count W in {1, 2, 3, 4, 6}
  - Far-stage offload budget in {0.00, 0.02, 0.05, 0.10, 0.20} (all official test views)
  - Transmittance decay floor beta in {0.00, 0.15, 0.25, 0.40, 0.60}
  - Output resolution target_w in {1280, 1920, 2560, 3840} (HD, Full-HD, 2K, 4K)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from csrc.build_ext import load_flowgs_ext
from flowgs.io_utils import load_ply, load_test_views
from benchmarks.run_cluster_distributed import (
    init_distributed,
    prepare_rank_partitions,
    benchmark_distributed_view,
)


def summarize_rows(rows: list[dict]) -> dict:
    arr = np.array([r["med_ms"] for r in rows], dtype=np.float64)
    return {
        "num_views": len(rows),
        "k1_med_ms": float(np.median(arr)),
        "k1_p95_ms": float(np.percentile(arr, 95)),
        "k1_p99_ms": float(np.percentile(arr, 99)),
        "k1_max_ms": float(np.max(arr)),
        "slo_60fps_pct": float(np.mean(arr <= 16.6667) * 100.0),
        "mb_mean": float(np.mean([r["total_bytes_mb"] for r in rows])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "drjohnson"])
    p.add_argument("--num_views", type=int, default=12)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--out", default="results/sens_and_scale.json")
    args = p.parse_args()

    rank, N = init_distributed()
    ext = load_flowgs_ext()
    data_root = Path(args.data_root)
    out = {
        "world_size": N,
        "config": vars(args),
        "sens_M": {},
        "sens_W": {},
        "sens_offload": {},
        "sens_beta": {},
        "scale_res": {},
    }

    for scene in args.scenes:
        sdir = data_root / scene
        means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"))
        sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1
        views_all = load_test_views(sdir, max_views=None)
        if args.num_views > 0 and args.num_views < len(views_all):
            idxs = np.linspace(0, len(views_all) - 1, args.num_views, dtype=int)
            views = [views_all[i] for i in idxs]
        else:
            views = views_all

        def eval_flowgs(M_val=128, W_val=4, offload_frac=0.05, beta=0.25, target_w=1920, vlist=None):
            if vlist is None:
                vlist = views
            parts = prepare_rank_partitions(means, quats, scales, opacities, sh, rank, N, M_val)
            f_idx, f_lsh, f_s2n, f_tree = parts["flow"]
            rows = []
            for cam, _ in vlist:
                r, _, _ = benchmark_distributed_view(
                    ext, rank, N, M_val,
                    means[f_idx], quats[f_idx], scales[f_idx], opacities[f_idx].contiguous(), sh[f_idx],
                    sh_deg, f_lsh, f_s2n, f_tree, cam, target_w,
                    "amortized", W_val, async_pipeline=(W_val > 1),
                    enable_skip=(W_val > 1), enable_offload=(W_val > 1 and offload_frac > 0),
                    patch_first=True, offload_frac=offload_frac, beta=beta, trials=args.trials,
                )
                rows.append(r)
            return summarize_rows(rows)

        # 1) Micro-shard granularity M
        out["sens_M"][scene] = {}
        for M_val in [16, 64, 128, 256, 512]:
            out["sens_M"][scene][str(M_val)] = eval_flowgs(M_val=M_val)

        # 2) Depth-stage count W
        out["sens_W"][scene] = {}
        for W_val in [1, 2, 3, 4, 6]:
            out["sens_W"][scene][str(W_val)] = eval_flowgs(W_val=W_val)

        # 3) Offload budget across ALL official test views
        out["sens_offload"][scene] = {}
        for f_val in [0.0, 0.02, 0.05, 0.10, 0.20]:
            out["sens_offload"][scene][f"{f_val:.2f}"] = eval_flowgs(offload_frac=f_val, vlist=views_all)

        # 4) Transmittance decay floor beta
        out["sens_beta"][scene] = {}
        for b_val in [0.0, 0.15, 0.25, 0.40, 0.60]:
            out["sens_beta"][scene][f"{b_val:.2f}"] = eval_flowgs(beta=b_val)

        # 5) Resolution scaling HD -> 4K (FlowGS vs. Grendel-GS vs. RetinaGS)
        out["scale_res"][scene] = {}
        parts_def = prepare_rank_partitions(means, quats, scales, opacities, sh, rank, N, max(128, 8 * N))
        f_idx, f_lsh, f_s2n, f_tree = parts_def["flow"]
        u_idx, u_lsh, u_s2n, _ = parts_def["unif"]
        r_idx, r_lsh, r_s2n, r_tree, r_aabbs, r_off, r_sh = parts_def["retina"]
        for tw_val in [1280, 1920, 2560, 3840]:
            fg_r, gr_r, rt_r = [], [], []
            for cam, _ in views:
                r1, _, _ = benchmark_distributed_view(
                    ext, rank, N, max(128, 8 * N),
                    means[f_idx], quats[f_idx], scales[f_idx], opacities[f_idx].contiguous(), sh[f_idx],
                    sh_deg, f_lsh, f_s2n, f_tree, cam, tw_val,
                    "amortized", 4, async_pipeline=True, enable_skip=True, enable_offload=True, trials=args.trials,
                )
                r2, _, _ = benchmark_distributed_view(
                    ext, rank, N, N,
                    means[u_idx], quats[u_idx], scales[u_idx], opacities[u_idx].contiguous(), sh[u_idx],
                    sh_deg, u_lsh, u_s2n, None, cam, tw_val,
                    "splat_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False, trials=args.trials,
                )
                r3, _, _ = benchmark_distributed_view(
                    ext, rank, N, N,
                    means[r_idx], quats[r_idx], scales[r_idx], opacities[r_idx].contiguous(), sh[r_idx],
                    sh_deg, r_lsh, r_s2n, r_tree, cam, tw_val,
                    "patch_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False, trials=args.trials,
                    partition_policy="static", retina_aabbs=r_aabbs, retina_g_off=r_off, retina_g_sh=r_sh,
                )
                fg_r.append(r1); gr_r.append(r2); rt_r.append(r3)
            out["scale_res"][scene][str(tw_val)] = {
                "flowgs": summarize_rows(fg_r),
                "grendel": summarize_rows(gr_r),
                "retinags": summarize_rows(rt_r),
            }
            if rank == 0:
                print(f"[{scene} Res={tw_val}] FlowGS={out['scale_res'][scene][str(tw_val)]['flowgs']['k1_med_ms']:.2f}ms", flush=True)

        del means, quats, scales, opacities, sh
        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2))
        print(f"[DONE] Saved {N}-node sensitivity & scalability results to {out_p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
