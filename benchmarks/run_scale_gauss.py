#!/usr/bin/env python3
"""
FlowGS Multi-Node Gaussian-Count Density Stress-Test Driver (1x-8x, up to 49.1M Gaussians).

Launches via `torchrun` across N Ethernet-connected GPUs (e.g., 16-node Jetson AGX Orin 10GbE):
  torchrun --nnodes=16 --nproc_per_node=1 --node_rank=$RANK \
           --master_addr=$MASTER_IP --master_port=29500 \
           benchmarks/run_scale_gauss.py --data_root $FLOWGS_DATA_ROOT

Applies a synthetic density-scaling split transform (seed 42) from 1x to 8x and executes real distributed
FlowGS, Grendel-GS, and RetinaGS across all ranks.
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
from flowgs.provenance import runtime_metadata
from flowgs.io_utils import load_ply, load_test_views
from benchmarks.run_cluster_distributed import (
    init_distributed,
    prepare_rank_partitions,
    benchmark_distributed_view,
)


def densify_scene(means, quats, scales, opacities, sh, factor: int, seed: int = 42):
    """Spatially contiguous k-way 3DGS densification split preserving physical opacity."""
    if factor == 1:
        return means, quats, scales, opacities, sh
    g = torch.Generator(device=means.device)
    g.manual_seed(seed + factor)
    inv_cbrt = 1.0 / (float(factor) ** (1.0 / 3.0))
    new_scales = scales * inv_cbrt
    m_reps = [means]
    for _ in range(1, factor):
        jitter = torch.randn(means.shape, generator=g, device=means.device, dtype=means.dtype) * (0.5 * scales)
        m_reps.append(means + jitter)
    m = torch.stack(m_reps, dim=1).reshape(-1, 3).contiguous()
    q = quats.unsqueeze(1).expand(-1, factor, -1).reshape(-1, 4).contiguous()
    s = new_scales.unsqueeze(1).expand(-1, factor, -1).reshape(-1, 3).contiguous()
    o = opacities.unsqueeze(1).expand(-1, factor).reshape(-1).contiguous()
    sh_out = sh.unsqueeze(1).expand(-1, factor, -1, -1).reshape(-1, sh.shape[1], sh.shape[2]).contiguous()
    return m, q, s, o, sh_out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "drjohnson"])
    p.add_argument("--factors", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--num_views", type=int, default=6)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--out", default="results/scale_gauss.json")
    args = p.parse_args()

    rank, N = init_distributed()
    ext = load_flowgs_ext()
    data_root = Path(args.data_root)
    out = {**runtime_metadata(), "world_size": N, "config": vars(args), "scale_gauss": {}}

    with torch.no_grad():
        for scene in args.scenes:
            sdir = data_root / scene
            bm, bq, bs, bo, bsh = load_ply(str(sdir / "point_cloud.ply"), device="cpu")
            sh_deg = int(round(math.sqrt(bsh.shape[1]))) - 1
            views_all = load_test_views(sdir, max_views=None)
            idxs = np.linspace(0, len(views_all) - 1, min(args.num_views, len(views_all)), dtype=int)
            views = [views_all[i] for i in idxs]
            out["scale_gauss"][scene] = {}

            for fac in args.factors:
                m, q, s, o, sh = densify_scene(bm, bq, bs, bo, bsh, fac)
                n_gauss = int(m.shape[0])
                M_val = max(128, 8 * N)
                parts = prepare_rank_partitions(m, q, s, o, sh, rank, N, M_val)
                f_idx, f_lsh, f_s2n, f_tree = parts["flow"]
                u_idx, u_lsh, u_s2n, _ = parts["unif"]
                r_idx, r_lsh, r_s2n, r_tree, r_aabbs, r_off, r_sh = parts["retina"]
                f_sel, u_sel, r_sel = f_idx.cpu(), u_idx.cpu(), r_idx.cpu()
                fm, fq, fs, fo, fsh = m[f_sel].cuda().contiguous(), q[f_sel].cuda().contiguous(), s[f_sel].cuda().contiguous(), o[f_sel].cuda().contiguous(), sh[f_sel].cuda().contiguous()
                um, uq, us, uo, ush = m[u_sel].cuda().contiguous(), q[u_sel].cuda().contiguous(), s[u_sel].cuda().contiguous(), o[u_sel].cuda().contiguous(), sh[u_sel].cuda().contiguous()
                rm, rq, rs, ro, rsh = m[r_sel].cuda().contiguous(), q[r_sel].cuda().contiguous(), s[r_sel].cuda().contiguous(), o[r_sel].cuda().contiguous(), sh[r_sel].cuda().contiguous()

                res_by_m = {"flowgs": [], "grendel": [], "retinags": []}
                for cam, _ in views:
                    r_fg, _, _ = benchmark_distributed_view(
                        ext, rank, N, M_val,
                        fm, fq, fs, fo, fsh,
                        sh_deg, f_lsh, f_s2n, f_tree, cam, 1920,
                        "amortized", 4, async_pipeline=True, enable_skip=True, enable_offload=True,
                        trials=args.trials, partition_policy="hybrid2d",
                    )
                    r_gr, _, _ = benchmark_distributed_view(
                        ext, rank, N, N,
                        um, uq, us, uo, ush,
                        sh_deg, u_lsh, u_s2n, None, cam, 1920,
                        "splat_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                        trials=args.trials, partition_policy="count2d",
                    )
                    r_rt, _, _ = benchmark_distributed_view(
                        ext, rank, N, N,
                        rm, rq, rs, ro, rsh,
                        sh_deg, r_lsh, r_s2n, r_tree, cam, 1920,
                        "patch_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False, trials=args.trials,
                        partition_policy="static", retina_aabbs=r_aabbs, retina_g_off=r_off, retina_g_sh=r_sh,
                    )
                    res_by_m["flowgs"].append(r_fg)
                    res_by_m["grendel"].append(r_gr)
                    res_by_m["retinags"].append(r_rt)
                del fm, fq, fs, fo, fsh, um, uq, us, uo, ush, rm, rq, rs, ro, rsh

                entry = {"n_gauss": n_gauss, "fp32_gb": round(n_gauss * 236.0 / 1e9, 2)}
                for m_name, rows in res_by_m.items():
                    entry[m_name] = {
                        "k1_med_ms": float(np.median([x["med_ms"] for x in rows])),
                        "k1_p95_ms": float(np.percentile([x["med_ms"] for x in rows], 95)),
                        "mb_mean": float(np.mean([x["total_bytes_mb"] for x in rows])),
                    }
                out["scale_gauss"][scene][f"{fac}x"] = entry
                if rank == 0:
                    print(
                        f"[{scene} {fac}x | {n_gauss/1e6:5.2f}M] "
                        f"FlowGS={entry['flowgs']['k1_med_ms']:6.2f}ms ({entry['flowgs']['mb_mean']:5.1f}MB) | "
                        f"Grendel={entry['grendel']['k1_med_ms']:6.2f}ms | Retina={entry['retinags']['k1_med_ms']:6.2f}ms",
                        flush=True,
                    )
                if fac > 1:
                    del m, q, s, o, sh
                gc.collect()
                torch.cuda.empty_cache()

            del bm, bq, bs, bo, bsh
            gc.collect()
            torch.cuda.empty_cache()

    if rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2))
        print(f"[DONE] Saved {N}-node Gaussian-count scaling results to {out_p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
