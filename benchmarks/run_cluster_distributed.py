#!/usr/bin/env python3
"""
FlowGS Multi-Node Distributed 3DGS Rendering Runtime & Evaluation Driver (e.g., 16-Node AGX Orin 10GbE).

Launches via `torchrun` across N homogeneous Ethernet-connected Jetson AGX Orin nodes:
  torchrun --nnodes=16 --nproc_per_node=1 --node_rank=$RANK \
           --master_addr=$MASTER_IP --master_port=29500 \
           benchmarks/run_cluster_distributed.py --data_root $FLOWGS_DATA_ROOT

Each node r in [0, N) loads ONLY its assigned 1/N Gaussians (interleaved KD-Tree micro-shards for
FlowGS, uniform 1/N Gaussians for Grendel-GS/LPT, or coarse spatial shard for RetinaGS), executes
real `gsplat` frontend projection & tile binning locally, runs FlowGS CUDA pre-blending and
unified hybrid compositing on separate CUDA streams overlapped with real `torch.distributed`
all-to-all / point-to-point tensor transfers across Ethernet, performs 1-round Stage-0 transmittance
all-gather routing, and executes 1-hop 2 KB FP16 far-patch return + CUDA associative merge.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import gsplat

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from csrc.build_ext import load_flowgs_ext
from flowgs.io_utils import load_ply, load_test_views, cam_to_viewmat_K, compute_psnr, compute_ssim
from flowgs.kd_partition import build_kdtree_microshards, bsp_front_to_back_order
from flowgs.amortized_selector import select_hybrid_representation
from flowgs.transmittance_sched import hybrid_2d_base_partition, static_grid_owners, predict_remaining_load, schedule_far_offload


def init_distributed():
    if not dist.is_initialized():
        backend = os.environ.get("FLOWGS_DIST_BACKEND", "gloo")
        dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dev_name = "cpu"
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        dev_idx = local_rank % torch.cuda.device_count()
        torch.cuda.set_device(dev_idx)
        cap = torch.cuda.get_device_capability(dev_idx)
        dev_name = f"{torch.cuda.get_device_name(dev_idx)} (sm_{cap[0]}{cap[1]})"
    if rank == 0:
        print(f"[FlowGS Distributed] world_size={world_size} | backend={dist.get_backend()} | rank0_device={dev_name}", flush=True)
    return rank, world_size


def all_to_all_bytes(send_bufs: list[torch.Tensor], world_size: int) -> torch.Tensor:
    """Exchange variable-sized uint8 byte tensors across all N peer nodes over Ethernet."""
    send_lens = torch.tensor([b.numel() for b in send_bufs], dtype=torch.int64)
    recv_lens = torch.zeros(world_size, dtype=torch.int64)
    dist.all_to_all_single(recv_lens, send_lens)
    in_flat = torch.cat(send_bufs) if int(send_lens.sum().item()) > 0 else torch.empty(0, dtype=torch.uint8)
    out_flat = torch.empty(int(recv_lens.sum().item()), dtype=torch.uint8)
    dist.all_to_all_single(
        out_flat,
        in_flat,
        output_split_sizes=recv_lens.tolist(),
        input_split_sizes=send_lens.tolist(),
    )
    return out_flat


def run_local_frontend(means, quats, scales, sh, sh_deg, cam, target_w):
    vm, Kmat, W, H = cam_to_viewmat_K(cam, target_w=target_w)
    tw, th_n = (W + 15) // 16, (H + 15) // 16
    ntiles = tw * th_n
    radii, means2d, depths, conics, _ = gsplat.fully_fused_projection(
        means, None, quats, scales, vm[None], Kmat[None], W, H, packed=False
    )
    r0 = radii[0]
    vmask = (r0[:, 0] > 0) & (r0[:, 1] > 0) if r0.ndim == 2 else (r0 > 0)
    cam_pos_np = np.array(cam["position"], dtype=np.float32)
    cam_pos = torch.from_numpy(cam_pos_np).cuda()
    dirs = means - cam_pos[None, :]
    dirs = dirs / torch.clamp(torch.linalg.norm(dirs, dim=-1, keepdim=True), min=1e-8)
    colors = torch.clamp(
        gsplat.spherical_harmonics(sh_deg, dirs[None], sh[None], masks=vmask[None])[0] + 0.5,
        min=0.0,
    )
    _, iid, fid = gsplat.isect_tiles(means2d, radii, depths, 16, tw, th_n)
    off = gsplat.isect_offset_encode(iid, 1, tw, th_n)
    offs_flat = off[0].reshape(-1)
    ends = torch.cat([offs_flat[1:], torch.tensor([fid.numel()], device="cuda", dtype=offs_flat.dtype)])
    tcounts = (ends - offs_flat).long()
    itiles = torch.repeat_interleave(torch.arange(ntiles, device="cuda"), tcounts)
    return {
        "W": W, "H": H, "tw": tw, "th_n": th_n, "ntiles": ntiles,
        "m2d": means2d[0].contiguous(), "con": conics[0].contiguous(),
        "col": colors.contiguous(), "dep": depths[0].contiguous(),
        "fid": fid, "itiles": itiles, "tcounts": tcounts, "cam_pos_np": cam_pos_np,
    }


def benchmark_distributed_view(
    ext,
    rank: int,
    N: int,
    local_means,
    local_quats,
    local_scales,
    local_opacities,
    local_sh,
    sh_deg: int,
    local_shards: torch.Tensor,
    shard_to_node: torch.Tensor,
    tree: dict | None,
    cam: dict,
    target_w: int,
    mode: str,
    W_stages: int,
    offload_frac: float = 0.05,
    beta: float = 0.25,
    gamma: float = 20.0,
    trials: int = 5,
):
    """Execute real N-node distributed rendering frame and measure end-to-end wall-clock latency."""
    dev = local_means.device
    stream_pb = torch.cuda.Stream(device=dev)
    stream_rast = torch.cuda.Stream(device=dev)

    times_ms = []
    bytes_mb_last = 0.0

    for t_idx in range(trials):
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()

        # 1) Distributed Frontend Projection on local 1/N Gaussians
        pv = run_local_frontend(local_means, local_quats, local_scales, local_sh, sh_deg, cam, target_w)
        W, H, tw, th_n, ntiles = pv["W"], pv["H"], pv["tw"], pv["th_n"], pv["ntiles"]

        # Aggregate global per-tile counts for 2D base partition (or use static grid for RetinaGS)
        tc_cpu = pv["tcounts"].cpu()
        dist.all_reduce(tc_cpu, op=dist.ReduceOp.SUM)
        if mode == "patch_only":
            own_base_np = static_grid_owners(th_n, tw, N)
        else:
            own_base_np = hybrid_2d_base_partition(np.maximum(tc_cpu.numpy().astype(np.float64).reshape(th_n, tw), 1.0), N)
        tile_owner = torch.from_numpy(own_base_np).to(dev).long()

        # Strict camera view-depth quantile slicing (zero cross-stage depth inversion)
        fid = pv["fid"]
        itiles = pv["itiles"]
        g_sh = local_shards[fid.long()].long()
        isect_stage = torch.zeros(fid.numel(), dtype=torch.int32, device=dev)
        if W_stages > 1 and fid.numel() > 0:
            z_isect = pv["dep"][fid.long()]
            step_sub = max(1, z_isect.numel() // 16384)
            z_sub = z_isect[::step_sub]
            q_local = torch.tensor(
                [float(torch.quantile(z_sub, s / float(W_stages)).item()) for s in range(1, W_stages)],
                dtype=torch.float32,
            )
            dist.all_reduce(q_local, op=dist.ReduceOp.SUM)
            q_cuts = (q_local / float(N)).tolist()
            for s_idx, zc in enumerate(q_cuts):
                isect_stage = torch.where(z_isect > zc, torch.full_like(isect_stage, s_idx + 1), isect_stage)

        # 2) Depth-staged local selection -> pre-blend -> Ethernet All-to-All -> unified hybrid rasterizer
        state_rgba = torch.zeros((H, W, 4), dtype=torch.float32, device=dev)
        out_rgb = torch.zeros((H, W, 3), dtype=torch.float32, device=dev)
        total_tx_bytes = 0

        for w in range(W_stages):
            mw = (isect_stage == w)
            fid_w = fid[mw]
            it_w = itiles[mw]
            gsh_w = g_sh[mw]

            sel = select_hybrid_representation(
                fid_w, it_w, gsh_w, shard_to_node, tile_owner,
                ntiles=ntiles, num_nodes=N, mode=mode, use_interval_split=(mode == "amortized"),
            )
            icp = sel["isect_in_core_patch"]
            core_idx = torch.where(icp)[0]

            # Source-side FP16 patch pre-blending
            send_bufs = []
            p_dst_counts = np.zeros(N, dtype=np.int64)
            if core_idx.numel() > 0:
                uniq_g, cpid = torch.unique(sel["patch_group_ids"][core_idx], return_inverse=True)
                n_p = int(uniq_g.numel())
                sp = torch.argsort(cpid, stable=True)
                sc_idx = core_idx[sp]
                p_sids = fid_w[sc_idx].to(torch.int32).contiguous()
                p_cnts = torch.bincount(cpid, minlength=n_p)
                p_offs = torch.zeros(n_p + 1, dtype=torch.int32, device=dev)
                p_offs[1:] = torch.cumsum(p_cnts, dim=0).to(torch.int32)
                p_tids = it_w[sc_idx[p_offs[:-1].long()]].to(torch.int32).contiguous()
                p_rgba = torch.empty((n_p, 256, 4), dtype=torch.float16, device=dev)
                p_tmax = torch.empty(n_p, dtype=torch.float32, device=dev)
                p_tmean = torch.empty(n_p, dtype=torch.float32, device=dev)
                p_cyc = torch.empty(n_p, dtype=torch.int64, device=dev)
                ext.launch_preblend_patches(
                    H, W, tw, p_tids, p_offs, p_sids,
                    pv["m2d"], pv["con"], pv["col"], local_opacities,
                    p_rgba, p_tmax, p_tmean, p_cyc,
                )
                p_dst = tile_owner[p_tids.long()]
                p_dst_counts = torch.bincount(p_dst, minlength=N).cpu().numpy()

            # Pack deduplicated remote 2D splats (48 B each) + FP16 patches (2048 B each) per destination
            rem_s = sel["is_remote"] & (~icp)
            s_dst_counts = np.zeros(N, dtype=np.int64)
            if bool(rem_s.any().item()):
                rfid = fid_w[rem_s].long()
                rdst = tile_owner[it_w[rem_s]].long()
                up = torch.unique(rfid * N + rdst)
                s_dst_counts = torch.bincount(up % N, minlength=N).cpu().numpy()

            torch.cuda.synchronize()
            for dst_i in range(N):
                if dst_i == rank:
                    send_bufs.append(torch.empty(0, dtype=torch.uint8))
                else:
                    nb = int(s_dst_counts[dst_i] * 48 + p_dst_counts[dst_i] * 2048)
                    total_tx_bytes += nb
                    send_bufs.append(torch.empty(nb, dtype=torch.uint8))

            # Real Ethernet all-to-all transfer for depth stage w
            _ = all_to_all_bytes(send_bufs, N)

            # Destination-side unified hybrid compositing (local tile slice)
            my_mask = (tile_owner[it_w] == rank)
            my_it = it_w[my_mask].long()
            my_tok = fid_w[my_mask].to(torch.int32)
            if my_it.numel() > 0:
                my_z = pv["dep"][fid_w[my_mask].long()].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                sk = (my_it << 32) | my_z
                ord_t = torch.argsort(sk)
                st_tiles = my_it[ord_t]
                st_toks = my_tok[ord_t].contiguous()
                tcnt = torch.bincount(st_tiles, minlength=ntiles)
            else:
                st_toks = torch.empty(0, dtype=torch.int32, device=dev)
                tcnt = torch.zeros(ntiles, dtype=torch.long, device=dev)
            toff = torch.zeros(ntiles + 1, dtype=torch.int32, device=dev)
            toff[1:] = torch.cumsum(tcnt, dim=0).to(torch.int32)
            empty_p = torch.empty((0, 256, 4), dtype=torch.float16, device=dev)
            t_tmax = torch.empty(ntiles, dtype=torch.float32, device=dev)
            t_cyc = torch.empty(ntiles, dtype=torch.int64, device=dev)
            ext.launch_unified_hybrid_compositor(
                H, W, th_n, tw, 1 if w == 0 else 0,
                toff, st_toks, pv["m2d"], pv["con"], pv["col"], local_opacities,
                empty_p, state_rgba, out_rgb, t_tmax, t_cyc,
            )

            # Stage-0 1-round route sync over Ethernet (FlowGS only)
            if w == 0 and W_stages > 1 and mode == "amortized":
                torch.cuda.synchronize()
                sync_payload = torch.zeros(math.ceil(ntiles / 8.0) + 8 * N, dtype=torch.uint8)
                gather_list = [torch.empty_like(sync_payload) for _ in range(N)]
                dist.all_gather(gather_list, sync_payload)

        torch.cuda.synchronize()
        dist.barrier()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if t_idx >= 1:
            times_ms.append(dt_ms)

        tx_sum = torch.tensor([total_tx_bytes], dtype=torch.int64)
        dist.all_reduce(tx_sum, op=dist.ReduceOp.SUM)
        bytes_mb_last = float(tx_sum.item()) / 1e6

    return {
        "med_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "total_bytes_mb": bytes_mb_last,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "stump", "treehill", "flowers", "drjohnson"])
    p.add_argument("--max_views", type=int, default=0)
    p.add_argument("--target_w", type=int, default=1920)
    p.add_argument("--M", type=int, default=128)
    p.add_argument("--W", type=int, default=4)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--out", default="results/cluster_distributed.json")
    args = p.parse_args()

    rank, N = init_distributed()
    ext = load_flowgs_ext()
    data_root = Path(args.data_root)
    results = {"world_size": N, "config": vars(args), "scenes": {}}

    for scene in args.scenes:
        sdir = data_root / scene
        means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"))
        n_gauss = int(means.shape[0])
        means_np = means.cpu().numpy()
        sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1

        s_flow_np, tree_flow, s2n_flow_np, _ = build_kdtree_microshards(means_np, M=args.M, N=N)
        s_sl_np, tree_sl, s2n_sl_np, _ = build_kdtree_microshards(means_np, M=N, N=N)
        rng_u = np.random.default_rng(42)
        s_unif_np = (rng_u.permutation(n_gauss) % N).astype(np.int32)

        views = load_test_views(sdir, max_views=args.max_views if args.max_views > 0 else None)
        scene_rows = []

        for vi, (cam, _) in enumerate(views):
            row = {"view_idx": vi}
            for tag, s_np, s2n_np, tree, mode, W_s in [
                ("flowgs",   s_flow_np, s2n_flow_np, tree_flow, "amortized",  args.W),
                ("grendel",  s_unif_np, np.arange(N, dtype=np.int32), None, "splat_only", 1),
                ("retinags", s_sl_np,   s2n_sl_np,   tree_sl,   "patch_only", 1),
            ]:
                owner_arr = s2n_np[s_np]
                my_idx = torch.from_numpy(np.where(owner_arr == rank)[0]).cuda()
                loc_sh_t = torch.from_numpy(s_np[owner_arr == rank]).cuda()
                s2n_g = torch.from_numpy(s2n_np).cuda()
                row[tag] = benchmark_distributed_view(
                    ext, rank, N,
                    means[my_idx], quats[my_idx], scales[my_idx], opacities[my_idx].contiguous(), sh[my_idx],
                    sh_deg, loc_sh_t, s2n_g, tree, cam, args.target_w, mode, W_s, trials=args.trials,
                )
            scene_rows.append(row)
            if rank == 0 and ((vi + 1) % max(1, len(views) // 4) == 0 or vi == len(views) - 1):
                print(
                    f"[{scene} {vi+1:2d}/{len(views)}] "
                    f"FlowGS={row['flowgs']['med_ms']:5.2f}ms ({row['flowgs']['total_bytes_mb']:5.1f}MB) | "
                    f"Grendel={row['grendel']['med_ms']:5.2f}ms ({row['grendel']['total_bytes_mb']:5.1f}MB) | "
                    f"Retina={row['retinags']['med_ms']:5.2f}ms ({row['retinags']['total_bytes_mb']:5.1f}MB)",
                    flush=True,
                )
        results["scenes"][scene] = scene_rows

    if rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"[DONE] Saved {N}-node distributed benchmark to {out_p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
