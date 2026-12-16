#!/usr/bin/env python3
"""
FlowGS Multi-Node Overhead Scaling Profiler (Memory vs. N, Runtime Sync+Merge vs. N, KD-Tree Build vs. G).

Launches via `torchrun` across N Ethernet-connected GPUs (e.g., N in {4, 8, 16, 32}):
  torchrun --nnodes=16 --nproc_per_node=1 --node_rank=$RANK \
           --master_addr=$MASTER_IP --master_port=29500 \
           benchmarks/run_overhead_scaling.py --data_root $FLOWGS_DATA_ROOT

Component microbenchmarks. The control and merge timings use synthetic inputs:
  1) Sharded per-rank CUDA memory (`1/N` Gaussians + FP32 `[H,W,4]` state + `[H,W,3]` RGB +
     true 1-bit bit-packed `[ntiles, ceil(M/8)]` mask) alongside real `torch.cuda.memory_allocated()`
     and `torch.cuda.max_memory_allocated()`.
  2) Live compact 3.2 KB Stage-0 control sync (`pack_stage0_sync_compact` + `dist.all_reduce(SUM)` +
     `unpack_stage0_sync_compact` + `schedule_far_offload(..., use_ms=True)`) + CUDA `launch_associative_merge`.
  3) Offline balanced KD-Tree build time across 1x-8x Gaussian density.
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
from flowgs.provenance import resume_sweep
from flowgs.io_utils import load_ply, load_test_views, cam_to_viewmat_K
from flowgs.kd_partition import build_kdtree_microshards
from flowgs.transmittance_sched import static_grid_owners, schedule_far_offload
from benchmarks.run_cluster_distributed import (
    init_distributed,
    pack_stage0_sync_compact,
    unpack_stage0_sync_compact,
    build_bitpacked_patch_mask,
    tree_allreduce_sum,
)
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
    out = resume_sweep(out_p, rank)
    out["world_size"] = N
    out["ctrl_scope"] = "Synthetic load + local dummy merge. Excludes forecast, intervals and helper returns."
    for k in ["mem_N", "ctrl_N", "kd_scale"]:
        out.setdefault(k, {})

    with torch.no_grad():
        for sc in args.scenes:
            sdir = data_root / sc
            bm, bq, bs, bo, bsh = load_ply(str(sdir / "point_cloud.ply"), device="cpu")
            views = load_test_views(sdir, max_views=4)
            _, _, W, H = cam_to_viewmat_K(views[0][0], target_w=1920)
            tw, th_n = (W + 15) // 16, (H + 15) // 16
            ntiles = tw * th_n

            # 1) Real sharded per-rank CUDA footprint: transfer ONLY 1/N local shards to GPU (never full cloud!)
            n_g = int(bm.shape[0])
            loc_cnt = max(1, n_g // N)
            lo = rank * loc_cnt
            hi = n_g if rank == N - 1 else (lo + loc_cnt)
            bm_cpu = bm
            lm = bm[lo:hi].cuda().contiguous()
            lq = bq[lo:hi].cuda().contiguous()
            ls = bs[lo:hi].cuda().contiguous()
            lo_t = bo[lo:hi].cuda().contiguous()
            lsh = bsh[lo:hi].cuda().contiguous()
            del bq, bs, bo, bsh
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            state_tmp = torch.zeros((H, W, 4), dtype=torch.float32, device="cuda")
            rgb_tmp = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
            mask_u8 = build_bitpacked_patch_mask(
                torch.empty(0, dtype=torch.int32, device="cuda"),
                torch.empty(0, dtype=torch.int32, device="cuda"),
                ntiles, M, torch.device("cuda"),
            )
            torch.cuda.synchronize()

            shard_mb = ((lm.numel() + lq.numel() + ls.numel() + lo_t.numel() + lsh.numel()) * 4) / 1e6
            state_mb = (state_tmp.numel() * 4) / 1e6
            rgb_mb = (rgb_tmp.numel() * 4) / 1e6
            mask_kb = (mask_u8.numel() + ntiles * 2.0) / 1024.0
            live_alloc_mb = float(torch.cuda.memory_allocated()) / 1e6
            peak_alloc_mb = float(torch.cuda.max_memory_allocated()) / 1e6

            out["mem_N"].setdefault(sc, {})[str(N)] = {
                "shard_mb": round(shard_mb, 3),
                "state_mb": round(state_mb, 3),
                "rgb_buf_mb": round(rgb_mb, 3),
                "mask_kb": round(mask_kb, 2),
                "total_mb": round(shard_mb + state_mb + mask_kb / 1024.0, 3),
                "live_cuda_alloc_mb": round(live_alloc_mb, 3),
                "peak_cuda_alloc_mb": round(peak_alloc_mb, 3),
            }

            # 2) Live compact Stage-0 control sync (default W=4 -> n_far=2, 4324 B at 1080p) + C++ route solver + CUDA merge
            own_base_np = static_grid_owners(th_n, tw, N)
            own_base_i32 = torch.from_numpy(own_base_np.astype(np.int32)).contiguous()
            rng = np.random.default_rng(2026 + rank)
            w0_tmax = rng.uniform(0.0, 0.9, size=ntiles)
            w0_cyc = rng.uniform(5e4, 5e5, size=ntiles)
            w0_tok = rng.uniform(40.0, 300.0, size=ntiles)
            n_far = 2
            rem_s = rng.uniform(10.0, 200.0, size=(ntiles, n_far))
            rem_p = (rng.uniform(0.0, 1.0, size=(ntiles, n_far)) > 0.4).astype(np.float64) * 3.0

            sync_proto = pack_stage0_sync_compact(
                rank, N, ntiles, own_base_np, w0_tmax, w0_cyc, w0_tok, rem_s, rem_p,
                t_rast_w0_ms=1.5, eff_bw_gbps=8.65, offload_frac=0.05, beta=0.25, gamma=20.0,
            )
            sync_payload_bytes = int(sync_proto.numel() * 4)
            ret_ms = 2052 * 8 / (10.0 * 0.865e6)
            for _ in range(5):
                tmp_b = sync_proto.clone()
                tree_allreduce_sum(tmp_b, rank, N)
                ext.resolve_route_compact_cpp(tmp_b, own_base_i32, N, ntiles, n_far, 0.05, True, ret_ms, 0.11)
            dist.barrier()
            allred_us_runs, solve_us_runs, sync_us_runs = [], [], []
            for _ in range(30):
                tmp_b = sync_proto.clone()
                t0 = time.perf_counter()
                tree_allreduce_sum(tmp_b, rank, N)
                t1 = time.perf_counter()
                ext.resolve_route_compact_cpp(tmp_b, own_base_i32, N, ntiles, n_far, 0.05, True, ret_ms, 0.11)
                t2 = time.perf_counter()
                allred_us_runs.append((t1 - t0) * 1e6)
                solve_us_runs.append((t2 - t1) * 1e6)
                sync_us_runs.append((t2 - t0) * 1e6)
            sync_us = float(np.median(sync_us_runs))
            allred_us = float(np.median(allred_us_runs))
            solve_us = float(np.median(solve_us_runs))

            n_mig = max(1, int(round(ntiles * 0.05 / N)))
            mig_ids = torch.arange(n_mig, dtype=torch.int32, device="cuda")
            dummy_far = torch.zeros((n_mig, 256, 4), dtype=torch.float16, device="cuda")
            dummy_far[:, :, 3] = 1.0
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
            out.setdefault("ctrl_breakdown", {}).setdefault(sc, {})[str(N)] = {
                "n_far": n_far,
                "payload_bytes": sync_payload_bytes,
                "allreduce_us": round(allred_us, 2),
                "route_solve_cpp_us": round(solve_us, 2),
                "merge_gpu_us": round(merge_us, 2),
                "total_us": round(sync_us + merge_us, 2),
            }
            out.setdefault("ctrl_payload_bytes", {}).setdefault(sc, {})[str(N)] = sync_payload_bytes

            # 3) Offline KD-Tree build time across 1x-8x Gaussian counts (Rank 0)
            out["kd_scale"].setdefault(sc, {})
            if rank == 0:
                bm_r0 = bm_cpu.cuda()
                bq_r0 = torch.zeros((n_g, 4), device="cuda"); bq_r0[:, 0] = 1.0
                bs_r0 = torch.full((n_g, 3), 0.02, device="cuda")
                bo_r0 = torch.full((n_g,), 0.5, device="cuda")
                bsh_r0 = torch.zeros((n_g, 1, 3), device="cuda")
                for fac in [1, 2, 4, 6, 8]:
                    m_d, _, _, _, _ = densify_scene(bm_r0, bq_r0, bs_r0, bo_r0, bsh_r0, fac)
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
                del bm_r0, bq_r0, bs_r0, bo_r0, bsh_r0
            dist.barrier()
            del lm, lq, ls, lo_t, lsh, state_tmp, rgb_tmp, mask_u8, dummy_far, bm_cpu
            gc.collect()
            torch.cuda.empty_cache()

    if rank == 0:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2))
        print(f"[DONE] Saved {N}-node overhead scaling results to {out_p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
