#!/usr/bin/env python3
"""
FlowGS Multi-Node Overhead Scaling Profiler (Memory vs. N, Runtime Sync+Merge vs. N, KD-Tree Build vs. G).

Launches via `torchrun` across N Ethernet-connected GPUs (e.g., N in {4, 8, 16, 32}):
  torchrun --nnodes=16 --nproc_per_node=1 --node_rank=$RANK \
           --master_addr=$MASTER_IP --master_port=29500 \
           benchmarks/run_overhead_scaling.py --data_root $FLOWGS_DATA_ROOT
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from csrc.build_ext import load_flowgs_ext
from flowgs.io_utils import load_ply, load_test_views, cam_to_viewmat_K
from flowgs.kd_partition import build_kdtree_microshards
from benchmarks.run_cluster_distributed import init_distributed
from benchmarks.run_scale_gauss import densify_scene


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "drjohnson"])
    p.add_argument("--out", default="results/overhead_scaling.json")
    args = p.parse_args()

    rank, N = init_distributed()
    ext = load_flowgs_ext()
    data_root = Path(args.data_root)
    out_p = Path(args.out)
    M = max(128, 8 * N)
    if rank == 0 and out_p.exists():
        out = json.loads(out_p.read_text())
    else:
        out = {}
    out["world_size"] = N
    for k in ["mem_N", "ctrl_N", "kd_scale"]:
        out.setdefault(k, {})

    with torch.no_grad():
        for sc in args.scenes:
            sdir = data_root / sc
            bm, bq, bs, bo, bsh = load_ply(str(sdir / "point_cloud.ply"))
            views = load_test_views(sdir, max_views=4)
            _, _, W, H = cam_to_viewmat_K(views[0][0], target_w=1920)
            tw, th_n = (W + 15) // 16, (H + 15) // 16
            ntiles = tw * th_n

            # 1) Exact per-node HBM footprint: 1/N Gaussians + [H, W, 4] FP32 state + masks/LUTs
            total_fp32_bytes = (bm.numel() + bq.numel() + bs.numel() + bo.numel() + bsh.numel()) * 4
            shard_mb = (total_fp32_bytes / float(N)) / 1e6
            state_mb = (H * W * 4 * 4) / 1e6
            mask_kb = (ntiles * M / 8.0 + ntiles * 2.0) / 1024.0
            out["mem_N"].setdefault(sc, {})[str(N)] = {
                "shard_mb": round(shard_mb, 3),
                "state_mb": round(state_mb, 3),
                "mask_kb": round(mask_kb, 2),
                "total_mb": round(shard_mb + state_mb + mask_kb / 1024.0, 3),
            }

            # 2) Live Ethernet Stage-0 tree sync (`dist.all_reduce`) + CUDA `launch_associative_merge`
            sync_bytes = math.ceil(ntiles / 8.0) + 8 * N + 4 * int(round(ntiles * 0.05))
            sync_t = torch.zeros(max(1, sync_bytes // 4), dtype=torch.int32)
            for _ in range(5):
                dist.all_reduce(sync_t, op=dist.ReduceOp.SUM)
            dist.barrier()
            sync_us_runs = []
            for _ in range(20):
                t0 = time.perf_counter()
                dist.all_reduce(sync_t, op=dist.ReduceOp.SUM)
                sync_us_runs.append((time.perf_counter() - t0) * 1e6)
            sync_us = float(np.median(sync_us_runs))

            n_mig = max(1, int(round(ntiles * 0.05 / N)))
            mig_ids = torch.arange(n_mig, dtype=torch.int32, device="cuda")
            dummy_far = torch.zeros((n_mig, 256, 4), dtype=torch.float16, device="cuda")
            dummy_far[:, :, 3] = 1.0
            state_tmp = torch.zeros((H, W, 4), dtype=torch.float32, device="cuda")
            rgb_tmp = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
            for _ in range(5):
                ext.launch_associative_merge(H, W, tw, mig_ids, dummy_far, state_tmp, rgb_tmp)
            torch.cuda.synchronize()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            mts = []
            for _ in range(20):
                ev0.record()
                ext.launch_associative_merge(H, W, tw, mig_ids, dummy_far, state_tmp, rgb_tmp)
                ev1.record()
                torch.cuda.synchronize()
                mts.append(ev0.elapsed_time(ev1) * 1000.0)
            merge_us = float(np.median(mts))
            out["ctrl_N"].setdefault(sc, {})[str(N)] = round(sync_us + merge_us, 2)

            # 3) Offline KD-Tree build time across 1x-8x Gaussian counts (Rank 0)
            out["kd_scale"].setdefault(sc, {})
            if rank == 0:
                for fac in [1, 2, 4, 6, 8]:
                    m_d, _, _, _, _ = densify_scene(bm, bq, bs, bo, bsh, fac)
                    m_np = m_d.cpu().numpy()
                    t_runs = []
                    for _ in range(3):
                        _, _, _, bt = build_kdtree_microshards(m_np, M=128, N=16)
                        t_runs.append(bt)
                    out["kd_scale"][sc][f"{fac}x"] = {
                        "n_gauss": int(m_d.shape[0]),
                        "kd_s": round(float(np.median(t_runs)), 3),
                    }
                    if fac > 1:
                        del m_d
                    del m_np
                    gc.collect()
            dist.barrier()
            del bm, bq, bs, bo, bsh, state_tmp, rgb_tmp, dummy_far
            gc.collect()
            torch.cuda.empty_cache()

    if rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2))
        print(f"[DONE] Saved {N}-node overhead scaling results to {out_p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
