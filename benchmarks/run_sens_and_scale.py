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
  - Transmittance decay floor beta in {0.00, 0.15, 0.25, 0.40, 0.60, 1.00}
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
from flowgs.provenance import resume_sweep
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
        "trials_by_view": [r["trial_audit"] for r in rows],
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
    p.add_argument("--mode", choices=["all", "scale_N", "scale_bw", "sens", "scale_res"], default="all")
    p.add_argument("--bw_label", default="10", help="Active Ethernet rate label in GbE (5, 10, 25, or 40)")
    p.add_argument("--out", default="results/sens_and_scale.json")
    args = p.parse_args()

    rank, N = init_distributed()
    ext = load_flowgs_ext()
    data_root = Path(args.data_root)
    out_p = Path(args.out)

    # Merge into existing sens_and_scale.json across multi-size (4/8/16/32) and multi-rate (5/10/25/40 GbE) runs
    out = resume_sweep(out_p, rank)
    out["world_size"] = N
    out["config"] = vars(args)
    for k in ["sens_M", "sens_W", "sens_offload", "sens_beta", "scale_N", "scale_bw", "scale_res"]:
        out.setdefault(k, {})

    for scene in args.scenes:
        sdir = data_root / scene
        means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"), device="cpu")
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
            f_sel = f_idx.cpu()
            fm, fq, fs = means[f_sel].cuda().contiguous(), quats[f_sel].cuda().contiguous(), scales[f_sel].cuda().contiguous()
            fo, fsh = opacities[f_sel].cuda().contiguous(), sh[f_sel].cuda().contiguous()
            rows = []
            for cam, _ in vlist:
                r, _, _ = benchmark_distributed_view(
                    ext, rank, N, M_val,
                    fm, fq, fs, fo, fsh,
                    sh_deg, f_lsh, f_s2n, f_tree, cam, target_w,
                    "amortized", W_val, async_pipeline=(W_val > 1),
                    enable_skip=(W_val > 1), enable_offload=(W_val > 1 and offload_frac > 0),
                    patch_first=True, offload_frac=offload_frac, beta=beta, trials=args.trials,
                    partition_policy="hybrid2d", bw_gbps=float(args.bw_label),
                )
                rows.append(r)
            del fm, fq, fs, fo, fsh
            torch.cuda.empty_cache()
            return summarize_rows(rows)

        def eval_triple(target_w=1920):
            M_val = max(128, 8 * N)
            parts = prepare_rank_partitions(means, quats, scales, opacities, sh, rank, N, M_val)
            f_idx, f_lsh, f_s2n, f_tree = parts["flow"]
            u_idx, u_lsh, u_s2n, _ = parts["unif"]
            r_idx, r_lsh, r_s2n, r_tree, r_aabbs, r_off, r_sh = parts["retina"]
            f_sel, u_sel, r_sel = f_idx.cpu(), u_idx.cpu(), r_idx.cpu()
            fm, fq, fs, fo, fsh = means[f_sel].cuda().contiguous(), quats[f_sel].cuda().contiguous(), scales[f_sel].cuda().contiguous(), opacities[f_sel].cuda().contiguous(), sh[f_sel].cuda().contiguous()
            um, uq, us, uo, ush = means[u_sel].cuda().contiguous(), quats[u_sel].cuda().contiguous(), scales[u_sel].cuda().contiguous(), opacities[u_sel].cuda().contiguous(), sh[u_sel].cuda().contiguous()
            rm, rq, rs, ro, rsh = means[r_sel].cuda().contiguous(), quats[r_sel].cuda().contiguous(), scales[r_sel].cuda().contiguous(), opacities[r_sel].cuda().contiguous(), sh[r_sel].cuda().contiguous()
            fg_r, gr_r, rt_r = [], [], []
            for cam, _ in views:
                r1, _, _ = benchmark_distributed_view(
                    ext, rank, N, M_val,
                    fm, fq, fs, fo, fsh,
                    sh_deg, f_lsh, f_s2n, f_tree, cam, target_w,
                    "amortized", 4, async_pipeline=True, enable_skip=True, enable_offload=True,
                    trials=args.trials, partition_policy="hybrid2d", bw_gbps=float(args.bw_label),
                )
                r2, _, _ = benchmark_distributed_view(
                    ext, rank, N, N,
                    um, uq, us, uo, ush,
                    sh_deg, u_lsh, u_s2n, None, cam, target_w,
                    "splat_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                    trials=args.trials, partition_policy="count2d", bw_gbps=float(args.bw_label),
                )
                r3, _, _ = benchmark_distributed_view(
                    ext, rank, N, N,
                    rm, rq, rs, ro, rsh,
                    sh_deg, r_lsh, r_s2n, r_tree, cam, target_w,
                    "patch_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                    trials=args.trials, partition_policy="static", bw_gbps=float(args.bw_label),
                    retina_aabbs=r_aabbs, retina_g_off=r_off, retina_g_sh=r_sh,
                )
                fg_r.append(r1); gr_r.append(r2); rt_r.append(r3)
            del fm, fq, fs, fo, fsh, um, uq, us, uo, ush, rm, rq, rs, ro, rsh
            torch.cuda.empty_cache()
            return {
                "flowgs": summarize_rows(fg_r),
                "grendel": summarize_rows(gr_r),
                "retinags": summarize_rows(rt_r),
            }

        if args.mode in ("all", "scale_N"):
            out["scale_N"].setdefault(scene, {})[str(N)] = eval_triple(target_w=1920)
            if rank == 0:
                print(f"[{scene} N={N}] FlowGS={out['scale_N'][scene][str(N)]['flowgs']['k1_med_ms']:.2f}ms", flush=True)

        if args.mode in ("all", "scale_bw"):
            out["scale_bw"].setdefault(scene, {})[str(args.bw_label)] = eval_triple(target_w=1920)
            if rank == 0:
                print(f"[{scene} BW={args.bw_label}G] FlowGS={out['scale_bw'][scene][str(args.bw_label)]['flowgs']['k1_med_ms']:.2f}ms", flush=True)

        if args.mode in ("all", "sens"):
            out["sens_M"][scene] = {str(M_val): eval_flowgs(M_val=M_val) for M_val in [16, 64, 128, 256, 512]}
            out["sens_W"][scene] = {str(W_val): eval_flowgs(W_val=W_val) for W_val in [1, 2, 3, 4, 6]}
            out["sens_offload"][scene] = {f"{f_val:.2f}": eval_flowgs(offload_frac=f_val, vlist=views_all) for f_val in [0.0, 0.02, 0.05, 0.10, 0.20]}
            out["sens_beta"][scene] = {f"{b_val:.2f}": eval_flowgs(beta=b_val) for b_val in [0.0, 0.15, 0.25, 0.40, 0.60, 1.00]}

        if args.mode in ("all", "scale_res"):
            out["scale_res"][scene] = {}
            for tw_val in [1280, 1920, 2560, 3840]:
                out["scale_res"][scene][str(tw_val)] = eval_triple(target_w=tw_val)
                if rank == 0:
                    print(f"[{scene} Res={tw_val}] FlowGS={out['scale_res'][scene][str(tw_val)]['flowgs']['k1_med_ms']:.2f}ms", flush=True)

        del means, quats, scales, opacities, sh
        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2))
        print(f"[DONE] Saved {N}-node sensitivity & scalability results to {out_p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
