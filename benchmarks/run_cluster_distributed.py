#!/usr/bin/env python3
"""
FlowGS Multi-Node Distributed 3DGS Rendering Runtime & Evaluation Driver.

Launches via `torchrun` across N Ethernet-connected GPUs (e.g., 16-node Jetson AGX Orin 10GbE):
  torchrun --nnodes=16 --nproc_per_node=1 --node_rank=$RANK \
           --master_addr=$MASTER_IP --master_port=29500 \
           benchmarks/run_cluster_distributed.py --data_root $FLOWGS_DATA_ROOT

True asynchronous multi-node execution semantics (zero synthetic placeholders, zero analytic replay):
  1. Each rank r in [0, N) loads ONLY its assigned 1/N Gaussians (interleaved KD-Tree micro-shards
     for FlowGS, uniform 1/N Gaussians for Grendel-GS/LPT, or boundary-replicated KD-Tree sub-volume
     for RetinaGS) and runs `gsplat` frontend projection & tile binning locally.
  2. Dual hardware CUDA streams (`stream_comm`, `stream_pb`, `stream_rast`) and pinned host ring
     buffers overlap:
       - Stage-w deduplicated 48 B remote splat stream S_w (`dist.all_to_all_single(..., async_op=True)`)
         concurrently with Stage-w GPU FP16 patch pre-blending (`launch_preblend_patches` on `stream_pb`);
       - Stage-w patch stream P_w (`async_op=True`) concurrently with Stage-(w-1) unified hybrid
         rasterization (`launch_unified_hybrid_compositor` on `stream_rast`);
       - Single-round Stage-0 hardware residual transmittance sync (`dist.all_reduce(..., async_op=True)`)
         launched right after Stage 0 and hidden behind Stage-1 execution before steering Far Stages >= 2.
  3. Receivers unpack real remote 48 B splats & 2048 B FP16 patches, apply receiver-side 1-bit
     `M_patch[m, tau]` deduplication, merge local + remote tokens in one radix sort, and composite
     via `launch_unified_hybrid_compositor`.
  4. Idle helpers render Patch-First offloaded far-stage tiles from (0, 1) and return real 2048 B
     FP16 patches in 1 hop to home peers for `launch_associative_merge`.
  5. Rank 0 gathers the full distributed frame to verify PSNR/SSIM/LPIPS against ground truth and
     single-GPU FP32 `gsplat` reference and saves traceable per-view JSON logs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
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
from flowgs.io_utils import (
    load_ply,
    load_test_views,
    load_gt_tensor,
    cam_to_viewmat_K,
    compute_psnr,
    compute_ssim,
    LPIPSEvaluator,
)
from flowgs.kd_partition import (
    build_kdtree_microshards,
    bsp_front_to_back_order,
    build_retinags_boundary_membership,
)
from flowgs.amortized_selector import select_hybrid_representation
from flowgs.stage_pipeline import make_cam_params_tensor, expand_retinags_intersections
from flowgs.transmittance_sched import (
    hybrid_2d_base_partition,
    static_grid_owners,
    lpt_tile_owners,
    predict_remaining_load,
    schedule_far_offload,
)

SPLAT_WIRE_BYTES = 48        # 12 x 4 B: mx, my, c0, c1, c2, r, g, b, opac, depth, bbox_u32, shard_fb_u32
PATCH_HDR_BYTES = 12         # 3 x 4 B: tile_id(i32), depth_or_rank(f32), shard_id(i32)
PATCH_DATA_BYTES = 2048      # 16 x 16 x 4 x FP16 (or 4096 B for FP32 precision audit)
RET_PATCH_HDR_BYTES = 4      # tile_id(i32)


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


def start_all_to_all_async(send_bufs: list[torch.Tensor], world_size: int):
    """Launch non-blocking variable-sized uint8 All-to-All over Ethernet; returns (work, out_flat, recv_lens)."""
    send_lens = torch.tensor([b.numel() for b in send_bufs], dtype=torch.int64)
    recv_lens = torch.zeros(world_size, dtype=torch.int64)
    dist.all_to_all_single(recv_lens, send_lens)
    in_flat = torch.cat(send_bufs) if int(send_lens.sum().item()) > 0 else torch.empty(0, dtype=torch.uint8)
    out_flat = torch.empty(int(recv_lens.sum().item()), dtype=torch.uint8)
    work = dist.all_to_all_single(
        out_flat,
        in_flat,
        output_split_sizes=recv_lens.tolist(),
        input_split_sizes=send_lens.tolist(),
        async_op=True,
    )
    return work, out_flat, recv_lens.tolist()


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
        "m2d": means2d[0].contiguous(), "radii": r0.contiguous(),
        "con": conics[0].contiguous(),
        "col": colors.contiguous(), "dep": depths[0].contiguous(),
        "fid": fid, "itiles": itiles, "tcounts": tcounts,
        "cam_pos_np": cam_pos_np, "cam_params": make_cam_params_tensor(vm, Kmat),
    }


def pack_splat_stream_pinned(
    N: int,
    rank: int,
    tw: int,
    fid_w: torch.Tensor,
    it_w: torch.Tensor,
    gsh_w: torch.Tensor,
    icp: torch.Tensor,
    is_remote: torch.Tensor,
    is_fallback: torch.Tensor,
    cur_owner: torch.Tensor,
    m2d: torch.Tensor,
    con: torch.Tensor,
    col: torch.Tensor,
    opac: torch.Tensor,
    dep: torch.Tensor,
    stream_comm: torch.cuda.Stream,
) -> tuple[list[torch.Tensor], int]:
    """
    Pack deduplicated 48 B remote 2D splats onto pinned CPU buffers asynchronously on `stream_comm`.
    Separates normal cross-tile splats (bbox expanded, subject to M_patch dedup) from narrow-interval
    fallback splats (exact single tile, bypass M_patch without leaking into dense-core patch tiles).
    """
    dev = fid_w.device
    rem_s = is_remote & (~icp)
    if not bool(rem_s.any().item()):
        return [torch.empty(0, dtype=torch.uint8) for _ in range(N)], 0

    with torch.cuda.stream(stream_comm):
        rfid = fid_w[rem_s].long()
        rit = it_w[rem_s].long()
        rsh = gsh_w[rem_s].long()
        rdst = cur_owner[rit].long()
        rfb = is_fallback[rem_s]

        rec_parts, dst_parts = [], []

        # (A) Normal sparse remote splats: deduplicate once per (splat, dst) with exact covered tile bbox
        norm_m = ~rfb
        if bool(norm_m.any().item()):
            nfid, nit, nsh, ndst = rfid[norm_m], rit[norm_m], rsh[norm_m], rdst[norm_m]
            pair_k = nfid * N + ndst
            uniq_p, inv_p = torch.unique(pair_k, return_inverse=True)
            n_u = int(uniq_p.numel())
            u_fid = uniq_p // N
            u_dst = uniq_p % N
            tx = (nit % tw).to(torch.int32)
            ty = (nit // tw).to(torch.int32)
            tx0 = torch.full((n_u,), 1000000, dtype=torch.int32, device=dev).scatter_reduce_(0, inv_p, tx, reduce="amin", include_self=False)
            tx1 = torch.full((n_u,), -1, dtype=torch.int32, device=dev).scatter_reduce_(0, inv_p, tx, reduce="amax", include_self=False)
            ty0 = torch.full((n_u,), 1000000, dtype=torch.int32, device=dev).scatter_reduce_(0, inv_p, ty, reduce="amin", include_self=False)
            ty1 = torch.full((n_u,), -1, dtype=torch.int32, device=dev).scatter_reduce_(0, inv_p, ty, reduce="amax", include_self=False)
            u_sh = torch.zeros(n_u, dtype=torch.int32, device=dev).scatter_(0, inv_p, nsh.to(torch.int32))
            bbox_u32 = (
                (tx0.clamp(0, 255).to(torch.int64) & 0xFF)
                | ((tx1.clamp(0, 255).to(torch.int64) & 0xFF) << 8)
                | ((ty0.clamp(0, 255).to(torch.int64) & 0xFF) << 16)
                | ((ty1.clamp(0, 255).to(torch.int64) & 0xFF) << 24)
            ).to(torch.int32)
            recs_n = torch.empty((n_u, 12), dtype=torch.float32, device=dev)
            recs_n[:, 0:2] = m2d[u_fid]
            recs_n[:, 2:5] = con[u_fid]
            recs_n[:, 5:8] = col[u_fid]
            recs_n[:, 8] = opac[u_fid]
            recs_n[:, 9] = dep[u_fid]
            recs_n[:, 10] = bbox_u32.view(torch.float32)
            recs_n[:, 11] = u_sh.view(torch.float32)
            rec_parts.append(recs_n)
            dst_parts.append(u_dst)

        # (B) Narrow-interval fallback splats: exact single-tile records with bit 31 = 1 (zero patch-tile leakage)
        if bool(rfb.any().item()):
            ffid, fit, fsh, fdst = rfid[rfb], rit[rfb], rsh[rfb], rdst[rfb]
            txf = (fit % tw).clamp(0, 255).to(torch.int64) & 0xFF
            tyf = (fit // tw).clamp(0, 255).to(torch.int64) & 0xFF
            bbox_f = (txf | (txf << 8) | (tyf << 16) | (tyf << 24)).to(torch.int32)
            sh_fb = (fsh.to(torch.int64) | (1 << 31)).to(torch.int32)
            recs_f = torch.empty((ffid.numel(), 12), dtype=torch.float32, device=dev)
            recs_f[:, 0:2] = m2d[ffid]
            recs_f[:, 2:5] = con[ffid]
            recs_f[:, 5:8] = col[ffid]
            recs_f[:, 8] = opac[ffid]
            recs_f[:, 9] = dep[ffid]
            recs_f[:, 10] = bbox_f.view(torch.float32)
            recs_f[:, 11] = sh_fb.view(torch.float32)
            rec_parts.append(recs_f)
            dst_parts.append(fdst)

        all_recs = torch.cat(rec_parts, dim=0)
        all_dsts = torch.cat(dst_parts, dim=0)
        dst_ord = torch.argsort(all_dsts, stable=True)
        n_tot = int(all_recs.shape[0])
        recs_u8_gpu = all_recs[dst_ord].contiguous().view(torch.uint8).reshape(n_tot, SPLAT_WIRE_BYTES)
        # Asynchronous D2H into pinned host buffer on `stream_comm`
        pinned = torch.empty((n_tot, SPLAT_WIRE_BYTES), dtype=torch.uint8, pin_memory=True)
        pinned.copy_(recs_u8_gpu, non_blocking=True)
        dst_cnts = torch.bincount(all_dsts, minlength=N).cpu().numpy()

    stream_comm.synchronize()
    send_bufs: list[torch.Tensor] = []
    wire_bytes = 0
    off_s = 0
    for d in range(N):
        cnt = int(dst_cnts[d])
        if cnt > 0 and d != rank:
            send_bufs.append(pinned[off_s:off_s + cnt].reshape(-1))
            wire_bytes += cnt * SPLAT_WIRE_BYTES
        else:
            send_bufs.append(torch.empty(0, dtype=torch.uint8))
        off_s += cnt
    return send_bufs, wire_bytes


def pack_patch_stream_pinned(
    N: int,
    rank: int,
    cur_owner: torch.Tensor,
    p_tids: torch.Tensor,
    p_deps: torch.Tensor,
    p_shs: torch.Tensor,
    p_rgba: torch.Tensor,
    p_tx_mask: torch.Tensor,
    stream_pb: torch.cuda.Stream,
) -> tuple[list[torch.Tensor], int]:
    """Pack remote FP16/FP32 patches onto pinned host buffers asynchronously on `stream_pb`."""
    if p_tids.numel() == 0 or not bool(p_tx_mask.any().item()):
        return [torch.empty(0, dtype=torch.uint8) for _ in range(N)], 0

    dev = p_tids.device
    elem_bytes = 4 if p_rgba.dtype == torch.float32 else 2
    p_data_bytes = 256 * 4 * elem_bytes
    rec_bytes = PATCH_HDR_BYTES + p_data_bytes

    with torch.cuda.stream(stream_pb):
        tx_idx = torch.where(p_tx_mask)[0]
        pt_tx = p_tids[tx_idx]
        pd_tx = p_deps[tx_idx]
        ps_tx = p_shs[tx_idx]
        pr_tx = p_rgba[tx_idx]
        p_dst = cur_owner[pt_tx.long()]
        p_ord = torch.argsort(p_dst, stable=True)
        n_tx = int(tx_idx.numel())
        hdr = torch.empty((n_tx, 3), dtype=torch.int32, device=dev)
        hdr[:, 0] = pt_tx[p_ord].to(torch.int32)
        hdr[:, 1] = pd_tx[p_ord].to(torch.float32).view(torch.int32)
        hdr[:, 2] = ps_tx[p_ord].to(torch.int32)
        packed_gpu = torch.cat(
            [
                hdr.contiguous().view(torch.uint8).reshape(n_tx, PATCH_HDR_BYTES),
                pr_tx[p_ord].contiguous().view(torch.uint8).reshape(n_tx, p_data_bytes),
            ],
            dim=1,
        ).contiguous()
        pinned = torch.empty((n_tx, rec_bytes), dtype=torch.uint8, pin_memory=True)
        pinned.copy_(packed_gpu, non_blocking=True)
        p_cnts = torch.bincount(p_dst, minlength=N).cpu().numpy()

    stream_pb.synchronize()
    send_bufs: list[torch.Tensor] = []
    wire_bytes = 0
    off_p = 0
    for d in range(N):
        cnt = int(p_cnts[d])
        if cnt > 0 and d != rank:
            send_bufs.append(pinned[off_p:off_p + cnt].reshape(-1))
            wire_bytes += cnt * p_data_bytes
        else:
            send_bufs.append(torch.empty(0, dtype=torch.uint8))
        off_p += cnt
    return send_bufs, wire_bytes


def unpack_splats_gpu(recv_flat: torch.Tensor, dev: torch.device, stream: torch.cuda.Stream):
    n_bytes = int(recv_flat.numel())
    if n_bytes == 0:
        return (
            torch.empty((0, 2), dtype=torch.float32, device=dev),
            torch.empty((0, 3), dtype=torch.float32, device=dev),
            torch.empty((0, 3), dtype=torch.float32, device=dev),
            torch.empty(0, dtype=torch.float32, device=dev),
            torch.empty(0, dtype=torch.float32, device=dev),
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty(0, dtype=torch.int32, device=dev),
        )
    ns = n_bytes // SPLAT_WIRE_BYTES
    with torch.cuda.stream(stream):
        s_gpu = recv_flat.view(torch.float32).reshape(ns, 12).to(dev, non_blocking=True)
        return (
            s_gpu[:, 0:2].contiguous(),
            s_gpu[:, 2:5].contiguous(),
            s_gpu[:, 5:8].contiguous(),
            s_gpu[:, 8].contiguous(),
            s_gpu[:, 9].contiguous(),
            s_gpu[:, 10].contiguous().view(torch.int32),
            s_gpu[:, 11].contiguous().view(torch.int32),
        )


def unpack_patches_gpu(recv_flat: torch.Tensor, dev: torch.device, patch_dtype: torch.dtype, stream: torch.cuda.Stream):
    n_bytes = int(recv_flat.numel())
    elem_bytes = 4 if patch_dtype == torch.float32 else 2
    p_data_bytes = 256 * 4 * elem_bytes
    rec_bytes = PATCH_HDR_BYTES + p_data_bytes
    if n_bytes == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty(0, dtype=torch.float32, device=dev),
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty((0, 256, 4), dtype=patch_dtype, device=dev),
        )
    np_cnt = n_bytes // rec_bytes
    with torch.cuda.stream(stream):
        raw_gpu = recv_flat.reshape(np_cnt, rec_bytes).to(dev, non_blocking=True)
        hdr_gpu = raw_gpu[:, :PATCH_HDR_BYTES].contiguous().view(torch.int32)
        dat_gpu = raw_gpu[:, PATCH_HDR_BYTES:].contiguous().view(patch_dtype).reshape(np_cnt, 256, 4)
        return (
            hdr_gpu[:, 0].contiguous(),
            hdr_gpu[:, 1].contiguous().view(torch.float32),
            hdr_gpu[:, 2].contiguous(),
            dat_gpu,
        )


def expand_remote_splats_with_dedup(
    rem_bbox: torch.Tensor,
    rem_sh_fb: torch.Tensor,
    cur_owner: torch.Tensor,
    rank: int,
    tw: int,
    ntiles: int,
    M: int,
    patch_mask: torch.Tensor | None,
    splat_id_offset: int,
):
    """Expand unpacked remote splat bounding boxes onto owned tiles and apply 1-bit M_patch[m, tau] dedup."""
    dev = rem_bbox.device
    n_rem = rem_bbox.numel()
    if n_rem == 0:
        return torch.empty(0, dtype=torch.long, device=dev), torch.empty(0, dtype=torch.int32, device=dev)

    b64 = rem_bbox.to(torch.int64) & 0xFFFFFFFF
    tx0 = b64 & 0xFF
    tx1 = (b64 >> 8) & 0xFF
    ty0 = (b64 >> 16) & 0xFF
    ty1 = (b64 >> 24) & 0xFF
    wx = (tx1 - tx0 + 1).clamp(min=1)
    wy = (ty1 - ty0 + 1).clamp(min=1)
    area = wx * wy

    rep_s = torch.repeat_interleave(torch.arange(n_rem, device=dev, dtype=torch.long), area)
    cum = torch.cumsum(area, dim=0)
    within = torch.arange(rep_s.numel(), device=dev, dtype=torch.long) - torch.repeat_interleave(cum - area, area)
    wx_rep = wx[rep_s]
    dx = within % wx_rep
    dy = within // wx_rep
    tiles = (ty0[rep_s] + dy) * tw + (tx0[rep_s] + dx)
    keep = (tiles >= 0) & (tiles < ntiles)
    if bool(keep.any().item()):
        tiles = tiles[keep]
        rep_s = rep_s[keep]
        own_ok = (cur_owner[tiles] == rank)
        tiles = tiles[own_ok]
        rep_s = rep_s[own_ok]
    else:
        return torch.empty(0, dtype=torch.long, device=dev), torch.empty(0, dtype=torch.int32, device=dev)

    if tiles.numel() > 0 and patch_mask is not None:
        s64 = rem_sh_fb[rep_s].to(torch.int64) & 0xFFFFFFFF
        sh_id = (s64 & 0x7FFFFFFF).clamp(0, max(0, M - 1))
        is_fb = (s64 >> 31) != 0
        masked = patch_mask[sh_id * ntiles + tiles] & (~is_fb)
        surv = ~masked
        tiles = tiles[surv]
        rep_s = rep_s[surv]

    toks = (rep_s + splat_id_offset).to(torch.int32)
    return tiles, toks


def benchmark_distributed_view(
    ext,
    rank: int,
    N: int,
    M: int,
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
    async_pipeline: bool = True,
    enable_skip: bool = True,
    enable_offload: bool = True,
    patch_first: bool = True,
    offload_frac: float = 0.05,
    beta: float = 0.25,
    gamma: float = 20.0,
    trials: int = 5,
    partition_policy: str = "count2d",
    prev_tile_cyc: np.ndarray | None = None,
    patch_dtype: torch.dtype = torch.float16,
    retina_aabbs: torch.Tensor | None = None,
    retina_g_off: torch.Tensor | None = None,
    retina_g_sh: torch.Tensor | None = None,
    gt_img: torch.Tensor | None = None,
    ref_img: torch.Tensor | None = None,
    lpips_eval: LPIPSEvaluator | None = None,
):
    """
    Execute real N-node asynchronous distributed rendering with dual CUDA streams, pinned host buffers,
    non-blocking All-to-All overlap, hidden Stage-0 route sync, and 1-hop 2 KB associative merge.
    """
    dev = local_means.device
    stream_comm = torch.cuda.Stream(device=dev)
    stream_pb = torch.cuda.Stream(device=dev)
    stream_rast = torch.cuda.Stream(device=dev)

    times_ms = []
    fe_ms_list, pb_comm_ms_list, rast_ms_list, merge_ms_list = [], [], [], []
    bytes_mb_last = 0.0
    n_migrated_last = 0
    dead_pct_last = 0.0
    final_full_rgb = None
    last_tile_cyc_global = None

    # 1 warmup trial followed by `trials` steady-state measured trials (Sec. 6.1)
    for t_idx in range(trials + 1):
        torch.cuda.synchronize()
        dist.barrier()
        t_frame0 = time.perf_counter()

        # 1) Local Frontend Projection on rank's assigned 1/N Gaussians
        pv = run_local_frontend(local_means, local_quats, local_scales, local_sh, sh_deg, cam, target_w)
        W, H, tw, th_n, ntiles = pv["W"], pv["H"], pv["tw"], pv["th_n"], pv["ntiles"]

        # Exact global view-depth quantile cutpoints via 256-bin log-depth histogram piggybacked
        # onto the base-partition tile-count all-reduce (1 KB payload, exact global weighted CDF).
        if mode == "patch_only" and retina_g_off is not None and retina_g_sh is not None:
            fid, itiles, g_sh = expand_retinags_intersections(pv["fid"], pv["itiles"], retina_g_off, retina_g_sh)
            my_sh_mask = (shard_to_node[g_sh] == rank)
            fid, itiles, g_sh = fid[my_sh_mask], itiles[my_sh_mask], g_sh[my_sh_mask]
            rc_dict = {"shard_aabbs": retina_aabbs, "cam_params": pv["cam_params"]}
        else:
            fid = pv["fid"]
            itiles = pv["itiles"]
            g_sh = local_shards[fid.long()].long()
            rc_dict = None

        z_isect = pv["dep"][fid.long()] if fid.numel() > 0 else torch.empty(0, dtype=torch.float32, device=dev)
        n_hist_bins = 256
        log_z_min, log_z_max = -4.0, 7.0  # covers view depths [0.018, 1096.6] smoothly
        if W_stages > 1 and z_isect.numel() > 0:
            lz = torch.log(z_isect.clamp(min=math.exp(log_z_min), max=math.exp(log_z_max)))
            b_idx = ((lz - log_z_min) / (log_z_max - log_z_min) * n_hist_bins).long().clamp(0, n_hist_bins - 1)
            z_hist_loc = torch.bincount(b_idx, minlength=n_hist_bins).float().cpu()
        else:
            z_hist_loc = torch.zeros(n_hist_bins, dtype=torch.float32)

        agg_vec = torch.cat([pv["tcounts"].float().cpu(), z_hist_loc], dim=0)
        dist.all_reduce(agg_vec, op=dist.ReduceOp.SUM)
        tc_global = agg_vec[:ntiles].numpy().astype(np.float64)
        z_hist_global = agg_vec[ntiles:].numpy().astype(np.float64)

        q_cuts = []
        if W_stages > 1 and float(z_hist_global.sum()) > 0.0:
            cdf = np.cumsum(z_hist_global) / float(z_hist_global.sum())
            bin_edges = np.linspace(log_z_min, log_z_max, n_hist_bins + 1)
            for s in range(1, W_stages):
                target_q = s / float(W_stages)
                bi = int(np.searchsorted(cdf, target_q))
                bi = max(0, min(n_hist_bins - 1, bi))
                c_lo = cdf[bi - 1] if bi > 0 else 0.0
                c_hi = cdf[bi]
                frac = (target_q - c_lo) / max(1e-9, c_hi - c_lo)
                log_cut = bin_edges[bi] + np.clip(frac, 0.0, 1.0) * (bin_edges[bi + 1] - bin_edges[bi])
                q_cuts.append(float(math.exp(log_cut)))

        if partition_policy == "static" or mode == "patch_only":
            own_base_np = static_grid_owners(th_n, tw, N)
        elif partition_policy == "lpt":
            own_base_np = lpt_tile_owners(tc_global, N)
        elif partition_policy == "hist2d" and prev_tile_cyc is not None and len(prev_tile_cyc) == ntiles:
            own_base_np = hybrid_2d_base_partition(np.maximum(prev_tile_cyc.reshape(th_n, tw), 1.0), N)
        else:
            own_base_np = hybrid_2d_base_partition(np.maximum(tc_global.reshape(th_n, tw), 1.0), N)

        tile_owner_base = torch.from_numpy(own_base_np).to(dev).long()
        tile_owner_cur = tile_owner_base.clone()

        if tree is not None:
            bsp_ord = bsp_front_to_back_order(tree, pv["cam_pos_np"])
            bsp_rk_np = np.zeros(M, dtype=np.int32)
            for rk, sid_i in enumerate(bsp_ord):
                bsp_rk_np[sid_i] = rk
            bsp_rank = torch.from_numpy(bsp_rk_np).to(dev)
        else:
            bsp_rank = torch.arange(M, dtype=torch.int32, device=dev)

        # Deterministic boundary tie-handling: z_g == z_s assigned to stage s-1 -> (z_w, z_{w+1}]
        isect_stage = torch.zeros(fid.numel(), dtype=torch.int32, device=dev)
        if W_stages > 1 and fid.numel() > 0:
            for s_idx, zc in enumerate(q_cuts):
                isect_stage = torch.where(z_isect > zc, torch.full_like(isect_stage, s_idx + 1), isect_stage)

        torch.cuda.synchronize()
        t_after_fe = time.perf_counter()

        # 2) Asynchronous Depth-Staged Pipeline (dual CUDA streams + non-blocking all_to_all + hidden Stage-0 sync)
        state_rgba = torch.zeros((H, W, 4), dtype=torch.float32, device=dev)
        out_rgb = torch.zeros((H, W, 3), dtype=torch.float32, device=dev)
        total_tx_bytes = 0
        far_start_stage = 2 if W_stages >= 3 else 1
        alive_mask_gpu = torch.ones(ntiles, dtype=torch.bool, device=dev)
        own_far_np = own_base_np.copy()
        moved_mask = np.zeros(ntiles, dtype=bool)
        n_migrated = 0
        dead_pct = 0.0
        tile_cyc_accum = torch.zeros(ntiles, dtype=torch.float32, device=dev)

        # Pending async Stage-0 route-sync handle (hidden behind Stage 1!)
        sync_work = None
        sync_buf_cpu = None
        w0_tcnt_local = None

        t_pb_comm_acc = 0.0
        t_rast_acc = 0.0

        for w in range(W_stages):
            # Complete hidden Stage-0 sync just before entering Far Stage (w == far_start_stage)
            if w == far_start_stage and sync_work is not None:
                sync_work.wait()
                w0_tmax_g = sync_buf_cpu[0].numpy().astype(np.float64)
                w0_cyc_g = sync_buf_cpu[1].numpy().astype(np.float64)
                w0_tok_g = sync_buf_cpu[2].numpy().astype(np.float64)
                rem_s_np = sync_buf_cpu[3].numpy().astype(np.float64)
                rem_p_np = sync_buf_cpu[4].numpy().astype(np.float64)
                sync_work = None

                if enable_skip:
                    skip_bm = w0_tmax_g <= 1e-4
                    dead_pct = float(skip_bm.mean() * 100.0)
                    alive_mask_gpu = torch.from_numpy(~skip_bm).to(dev)
                if enable_offload:
                    pred_cyc, _ = predict_remaining_load(
                        w0_tmax_g, rem_s_np, rem_p_np, w0_cyc_g, w0_tok_g,
                        beta=beta, gamma=gamma, eps=1e-4,
                    )
                    own_far_np, moved_mask, n_migrated, sync_b = schedule_far_offload(
                        own_base_np, w0_cyc_g, pred_cyc, rem_p_np,
                        rem_splat_cnt=rem_s_np, num_nodes=N, offload_frac=offload_frac,
                        patch_first=patch_first, gamma=gamma,
                    )
                    total_tx_bytes += int(sync_b // max(1, N))
                    tile_owner_cur = torch.from_numpy(own_far_np).to(dev).long()
                    # Initialize helper tiles (own_far == rank != own_base) to (0, 0, 0, 1.0)
                    helper_tiles = np.where(moved_mask & (own_far_np == rank) & (own_base_np != rank))[0]
                    if len(helper_tiles) > 0:
                        stream_rast.synchronize()
                        for ht in helper_tiles:
                            ty_h, tx_h = divmod(int(ht), tw)
                            y0, y1 = ty_h * 16, min(H, (ty_h + 1) * 16)
                            x0, x1 = tx_h * 16, min(W, (tx_h + 1) * 16)
                            state_rgba[y0:y1, x0:x1, :3] = 0.0
                            state_rgba[y0:y1, x0:x1, 3] = 1.0

            t_s0 = time.perf_counter()
            mw = (isect_stage == w) & alive_mask_gpu[itiles]
            fid_w = fid[mw]
            it_w = itiles[mw]
            gsh_w = g_sh[mw]

            sel = select_hybrid_representation(
                fid_w, it_w, gsh_w, shard_to_node, tile_owner_cur,
                ntiles=ntiles, num_nodes=N, mode=mode,
                use_interval_split=(mode == "amortized"),
                patch_include_local=(rc_dict is not None),
                depths=pv["dep"], bsp_rank=bsp_rank,
                m2d=pv["m2d"], radii=pv["radii"], tw=tw, th=th_n,
            )
            icp = sel["isect_in_core_patch"]
            is_fb = sel["isect_is_fallback"]
            core_idx = torch.where(icp)[0]

            # (1) Launch non-blocking Stage-w splat stream S_w on `stream_comm` FIRST so Ethernet
            #     transfer overlaps with GPU pre-blending of P_w on `stream_pb`!
            s_send_bufs, s_wire_b = pack_splat_stream_pinned(
                N, rank, tw, fid_w, it_w, gsh_w, icp, sel["is_remote"], is_fb,
                tile_owner_cur, pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"],
                stream_comm,
            )
            total_tx_bytes += s_wire_b
            s_work, s_recv_flat, _ = start_all_to_all_async(s_send_bufs, N)

            # (2) Concurrently pre-blend Stage-w dense cores P_w on `stream_pb`
            with torch.cuda.stream(stream_pb):
                if core_idx.numel() > 0:
                    uniq_g, cpid = torch.unique(sel["patch_group_ids"][core_idx], return_inverse=True)
                    n_p = int(uniq_g.numel())
                    sp = torch.argsort(cpid, stable=True)
                    sc_idx = core_idx[sp]
                    p_sids = fid_w[sc_idx].to(torch.int32).contiguous()
                    p_cnts = torch.bincount(cpid, minlength=n_p)
                    p_offs = torch.zeros(n_p + 1, dtype=torch.int32, device=dev)
                    p_offs[1:] = torch.cumsum(p_cnts, dim=0).to(torch.int32)
                    first_pos = p_offs[:-1].long()
                    first_orig = sc_idx[first_pos]
                    p_tids = it_w[first_orig].to(torch.int32).contiguous()
                    p_shs = gsh_w[first_orig].to(torch.int32).contiguous()
                    p_deps = (
                        bsp_rank[p_shs.long()].to(torch.float32)
                        if mode == "patch_only"
                        else pv["dep"][p_sids[first_pos].long()].contiguous()
                    )
                    p_rgba = torch.empty((n_p, 256, 4), dtype=patch_dtype, device=dev)
                    p_tmax = torch.empty(n_p, dtype=torch.float32, device=dev)
                    p_tmean = torch.empty(n_p, dtype=torch.float32, device=dev)
                    p_cyc = torch.empty(n_p, dtype=torch.int64, device=dev)
                    if rc_dict is not None:
                        ext.launch_preblend_patches_retinags(
                            H, W, tw, p_tids, p_shs, p_offs, p_sids,
                            pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"],
                            rc_dict["shard_aabbs"], rc_dict["cam_params"],
                            p_rgba, p_tmax, p_tmean, p_cyc,
                        )
                        p_tx_mask = (tile_owner_cur[p_tids.long()] != rank) & (p_tmean < 0.99999)
                    else:
                        ext.launch_preblend_patches(
                            H, W, tw, p_tids, p_offs, p_sids,
                            pv["m2d"], pv["con"], pv["col"], local_opacities,
                            p_rgba, p_tmax, p_tmean, p_cyc,
                        )
                        p_tx_mask = (tile_owner_cur[p_tids.long()] != rank)
                else:
                    p_tids = torch.empty(0, dtype=torch.int32, device=dev)
                    p_deps = torch.empty(0, dtype=torch.float32, device=dev)
                    p_shs = torch.empty(0, dtype=torch.int32, device=dev)
                    p_rgba = torch.empty((0, 256, 4), dtype=patch_dtype, device=dev)
                    p_tx_mask = torch.empty(0, dtype=torch.bool, device=dev)

            # (3) Launch non-blocking Stage-w patch stream P_w while awaiting S_w
            p_send_bufs, p_wire_b = pack_patch_stream_pinned(
                N, rank, tile_owner_cur, p_tids, p_deps, p_shs, p_rgba, p_tx_mask, stream_pb,
            )
            total_tx_bytes += p_wire_b
            p_work, p_recv_flat, _ = start_all_to_all_async(p_send_bufs, N)

            # Wait for S_w and P_w transfers and unpack onto GPU on `stream_rast`
            s_work.wait()
            p_work.wait()
            t_s1 = time.perf_counter()
            t_pb_comm_acc += (t_s1 - t_s0) * 1000.0

            with torch.cuda.stream(stream_rast):
                rem_m2d, rem_con, rem_col, rem_opac, rem_dep, rem_bbox, rem_sh_fb = unpack_splats_gpu(
                    s_recv_flat, dev, stream_rast,
                )
                rem_ptids, rem_pdeps, rem_pshs, rem_prgba = unpack_patches_gpu(
                    p_recv_flat, dev, patch_dtype, stream_rast,
                )

                loc_p_mask = (tile_owner_cur[p_tids.long()] == rank) if p_tids.numel() > 0 else torch.empty(0, dtype=torch.bool, device=dev)
                if p_tids.numel() > 0 and bool(loc_p_mask.any().item()):
                    all_ptids = torch.cat([p_tids[loc_p_mask], rem_ptids], dim=0)
                    all_pdeps = torch.cat([p_deps[loc_p_mask], rem_pdeps], dim=0)
                    all_pshs = torch.cat([p_shs[loc_p_mask], rem_pshs], dim=0)
                    all_prgba = torch.cat([p_rgba[loc_p_mask], rem_prgba], dim=0).contiguous()
                else:
                    all_ptids, all_pdeps, all_pshs, all_prgba = rem_ptids, rem_pdeps, rem_pshs, rem_prgba

                # Receiver-side 1-bit deduplication mask M_patch[m, tau]
                patch_mask = None
                if all_ptids.numel() > 0 and mode == "amortized":
                    patch_mask = torch.zeros(M * ntiles, dtype=torch.bool, device=dev)
                    patch_mask[all_pshs.long().clamp(0, M - 1) * ntiles + all_ptids.long()] = True

                n_loc_g = local_means.shape[0]
                if rem_m2d.shape[0] > 0:
                    u_m2d = torch.cat([pv["m2d"], rem_m2d], dim=0).contiguous()
                    u_con = torch.cat([pv["con"], rem_con], dim=0).contiguous()
                    u_col = torch.cat([pv["col"], rem_col], dim=0).contiguous()
                    u_opac = torch.cat([local_opacities, rem_opac], dim=0).contiguous()
                    u_dep = torch.cat([pv["dep"], rem_dep], dim=0).contiguous()
                else:
                    u_m2d, u_con, u_col, u_opac, u_dep = pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"]

                loc_s_mask = (tile_owner_cur[it_w] == rank) & (~icp)
                loc_s_tiles = it_w[loc_s_mask].long()
                loc_s_toks = fid_w[loc_s_mask].to(torch.int32)
                rem_s_tiles, rem_s_toks = expand_remote_splats_with_dedup(
                    rem_bbox, rem_sh_fb, tile_owner_cur, rank, tw, ntiles, M, patch_mask, n_loc_g,
                )
                s_tiles = torch.cat([loc_s_tiles, rem_s_tiles], dim=0)
                s_toks = torch.cat([loc_s_toks, rem_s_toks], dim=0)
                s_deps = u_dep[s_toks.long()] if s_toks.numel() > 0 else torch.empty(0, dtype=torch.float32, device=dev)

                n_all_p = int(all_ptids.numel())
                if n_all_p > 0:
                    p_toks = (torch.arange(n_all_p, dtype=torch.int64, device=dev) | 0x80000000).to(torch.int32)
                    all_tiles = torch.cat([s_tiles, all_ptids.long()], dim=0)
                    all_toks = torch.cat([s_toks, p_toks], dim=0)
                    if mode == "patch_only":
                        sort_keys = (all_tiles << 32) | torch.cat([torch.zeros_like(s_tiles), all_pdeps.long()], dim=0)
                    else:
                        all_deps = torch.cat([s_deps, all_pdeps], dim=0)
                        dep_u32 = all_deps.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                        sort_keys = (all_tiles << 32) | dep_u32
                else:
                    all_tiles, all_toks = s_tiles, s_toks
                    dep_u32 = s_deps.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                    sort_keys = (all_tiles << 32) | dep_u32

                if all_tiles.numel() > 0:
                    ord_t = torch.argsort(sort_keys, stable=True)
                    st_tiles = all_tiles[ord_t]
                    st_toks = all_toks[ord_t].contiguous()
                    tcnt = torch.bincount(st_tiles, minlength=ntiles)
                else:
                    st_toks = torch.empty(0, dtype=torch.int32, device=dev)
                    tcnt = torch.zeros(ntiles, dtype=torch.long, device=dev)
                toff = torch.zeros(ntiles + 1, dtype=torch.int32, device=dev)
                toff[1:] = torch.cumsum(tcnt, dim=0).to(torch.int32)

                t_tmax = torch.empty(ntiles, dtype=torch.float32, device=dev)
                t_cyc = torch.empty(ntiles, dtype=torch.int64, device=dev)
                ext.launch_unified_hybrid_compositor(
                    H, W, th_n, tw, 1 if w == 0 else 0,
                    toff, st_toks, u_m2d, u_con, u_col, u_opac,
                    all_prgba, state_rgba, out_rgb, t_tmax, t_cyc,
                )
                tile_cyc_accum += torch.where(tile_owner_cur == rank, t_cyc.float(), torch.zeros_like(tile_cyc_accum))

            if not async_pipeline or w == 0 or w == W_stages - 1:
                stream_rast.synchronize()
            t_s2 = time.perf_counter()
            t_rast_acc += (t_s2 - t_s1) * 1000.0

            # Launch NON-BLOCKING single-round Stage-0 route sync hidden behind Stage 1 (w == 1)!
            if w == 0 and W_stages > 1 and (enable_skip or enable_offload):
                my_tf = (tile_owner_base == rank)
                loc_tmax = torch.where(my_tf, t_tmax, torch.zeros_like(t_tmax)).cpu()
                loc_cyc = torch.where(my_tf, t_cyc.float(), torch.zeros_like(t_tmax)).cpu()
                loc_tok = torch.where(my_tf, tcnt.float(), torch.zeros_like(t_tmax)).cpu()

                # Estimate local rank's far-stage splat & patch counts for joint sync
                far_m = (isect_stage >= far_start_stage)
                if bool(far_m.any().item()):
                    sel_f = select_hybrid_representation(
                        fid[far_m], itiles[far_m], g_sh[far_m], shard_to_node, tile_owner_base,
                        ntiles=ntiles, num_nodes=N, mode=mode, use_interval_split=(mode == "amortized"),
                        depths=pv["dep"], bsp_rank=bsp_rank,
                        m2d=pv["m2d"], radii=pv["radii"], tw=tw, th=th_n,
                    )
                    icp_f = sel_f["isect_in_core_patch"]
                    rs_loc = torch.bincount(itiles[far_m][~icp_f], minlength=ntiles).float().cpu()
                    if bool(icp_f.any().item()):
                        _, inv_gf = torch.unique(sel_f["patch_group_ids"][icp_f], return_inverse=True)
                        pg_tf = torch.zeros(int(inv_gf.max().item()) + 1, dtype=torch.long, device=dev)
                        pg_tf.scatter_(0, inv_gf, itiles[far_m][icp_f].long())
                        rp_loc = torch.bincount(pg_tf, minlength=ntiles).float().cpu()
                    else:
                        rp_loc = torch.zeros(ntiles, dtype=torch.float32)
                else:
                    rs_loc = torch.zeros(ntiles, dtype=torch.float32)
                    rp_loc = torch.zeros(ntiles, dtype=torch.float32)

                sync_buf_cpu = torch.stack([loc_tmax, loc_cyc, loc_tok, rs_loc, rp_loc], dim=0).contiguous()
                sync_work = dist.all_reduce(sync_buf_cpu, op=dist.ReduceOp.SUM, async_op=True)

        # 3) Real 1-hop 2 KB FP16 far-stage patch return from helpers + CUDA associative merge on home peers
        t_m0 = time.perf_counter()
        if n_migrated > 0:
            stream_rast.synchronize()
            ret_send: list[torch.Tensor] = []
            for d in range(N):
                if d == rank:
                    ret_send.append(torch.empty(0, dtype=torch.uint8))
                    continue
                ht_ids = np.where(moved_mask & (own_far_np == rank) & (own_base_np == d))[0]
                if len(ht_ids) == 0:
                    ret_send.append(torch.empty(0, dtype=torch.uint8))
                    continue
                patches_np = np.empty((len(ht_ids), 256, 4), dtype=np.float16)
                for k_i, ht in enumerate(ht_ids):
                    ty_h, tx_h = divmod(int(ht), tw)
                    y0, y1 = ty_h * 16, min(H, (ty_h + 1) * 16)
                    x0, x1 = tx_h * 16, min(W, (tx_h + 1) * 16)
                    blk = torch.zeros((16, 16, 4), dtype=torch.float16, device=dev)
                    blk[:y1 - y0, :x1 - x0, :] = state_rgba[y0:y1, x0:x1, :].to(torch.float16)
                    patches_np[k_i] = blk.reshape(256, 4).cpu().numpy()
                total_tx_bytes += len(ht_ids) * PATCH_DATA_BYTES
                hdr_b = np.frombuffer(struct.pack("<i", len(ht_ids)), dtype=np.uint8)
                tid_b = ht_ids.astype(np.int32).view(np.uint8)
                dat_b = patches_np.view(np.uint8).reshape(-1)
                ret_send.append(torch.from_numpy(np.concatenate([hdr_b, tid_b, dat_b]).copy()))

            r_work, ret_recv, ret_lens = start_all_to_all_async(ret_send, N)
            r_work.wait()
            raw_r = ret_recv.numpy()
            mig_tids_l, mig_rgba_l = [], []
            pos_r = 0
            for ln in ret_lens:
                if ln <= 0:
                    continue
                seg = raw_r[pos_r:pos_r + ln]
                pos_r += ln
                k_cnt = struct.unpack_from("<i", seg, 0)[0]
                if k_cnt > 0:
                    t_end = 4 + k_cnt * RET_PATCH_HDR_BYTES
                    mig_tids_l.append(seg[4:t_end].view(np.int32).copy())
                    mig_rgba_l.append(seg[t_end:t_end + k_cnt * PATCH_DATA_BYTES].view(np.float16).reshape(k_cnt, 256, 4).copy())
            if mig_tids_l:
                mig_tids_g = torch.from_numpy(np.concatenate(mig_tids_l)).to(dev).contiguous()
                mig_rgba_g = torch.from_numpy(np.concatenate(mig_rgba_l, axis=0)).to(dev).contiguous()
                with torch.cuda.stream(stream_rast):
                    ext.launch_associative_merge(H, W, tw, mig_tids_g, mig_rgba_g, state_rgba, out_rgb)

        torch.cuda.synchronize()
        dist.barrier()
        t_frame1 = time.perf_counter()

        if t_idx >= 1:
            times_ms.append((t_frame1 - t_frame0) * 1000.0)
            fe_ms_list.append((t_after_fe - t_frame0) * 1000.0)
            pb_comm_ms_list.append(t_pb_comm_acc)
            rast_ms_list.append(t_rast_acc)
            merge_ms_list.append((t_frame1 - t_m0) * 1000.0)

        tx_sum = torch.tensor([total_tx_bytes], dtype=torch.int64)
        dist.all_reduce(tx_sum, op=dist.ReduceOp.SUM)
        bytes_mb_last = float(tx_sum.item()) / 1e6
        n_migrated_last = int(n_migrated)
        dead_pct_last = float(dead_pct)

        if t_idx == trials:
            # Exact global per-stage active intersection distribution for load-balance audit
            st_cnt_loc = torch.bincount(isect_stage.long(), minlength=W_stages).float().cpu() if fid.numel() > 0 else torch.zeros(W_stages, dtype=torch.float32)
            dist.all_reduce(st_cnt_loc, op=dist.ReduceOp.SUM)
            st_sum = max(1.0, float(st_cnt_loc.sum().item()))
            stage_work_fracs = [round(float(x) / st_sum, 4) for x in st_cnt_loc.tolist()]

            cyc_cpu = tile_cyc_accum.cpu()
            dist.all_reduce(cyc_cpu, op=dist.ReduceOp.SUM)
            last_tile_cyc_global = cyc_cpu.numpy().astype(np.float64)

            own_2d = own_base_np.reshape(th_n, tw)
            pix_own = np.repeat(np.repeat(own_2d, 16, axis=0), 16, axis=1)[:H, :W]
            my_pix = torch.from_numpy((pix_own == rank).astype(np.float32)).to(dev).unsqueeze(-1)
            masked_rgb = (out_rgb.clamp(0.0, 1.0) * my_pix).cpu()
            dist.reduce(masked_rgb, dst=0, op=dist.ReduceOp.SUM)
            if rank == 0:
                final_full_rgb = masked_rgb.to(dev)

    med_t = float(np.median(times_ms))
    std_t = float(np.std(times_ms))
    max_dev_pct = float(np.max(np.abs(np.asarray(times_ms) - med_t)) / max(1e-6, med_t) * 100.0)
    out_rec = {
        "med_ms": med_t,
        "std_ms": std_t,
        "max_dev_pct": max_dev_pct,
        "p95_ms": float(np.percentile(times_ms, 95)),
        "fe_ms": float(np.median(fe_ms_list)),
        "pb_comm_ms": float(np.median(pb_comm_ms_list)),
        "be_ms": float(np.median(rast_ms_list)),
        "merge_ms": float(np.median(merge_ms_list)),
        "total_bytes_mb": bytes_mb_last,
        "n_migrated": n_migrated_last,
        "w0_dead_tile_pct": dead_pct_last,
        "stage_work_fracs": stage_work_fracs,
    }
    if rank == 0 and final_full_rgb is not None:
        if ref_img is not None:
            out_rec["psnr_vs_ref"] = float(compute_psnr(final_full_rgb, ref_img))
            out_rec["max_abs_err_vs_ref"] = float((final_full_rgb - ref_img).abs().max().item())
        if gt_img is not None:
            out_rec["psnr_gt"] = float(compute_psnr(final_full_rgb, gt_img))
            out_rec["ssim_gt"] = float(compute_ssim(final_full_rgb, gt_img))
            if lpips_eval is not None and lpips_eval.available:
                out_rec["lpips_gt"] = float(lpips_eval(final_full_rgb, gt_img))
    return out_rec, final_full_rgb, last_tile_cyc_global


def render_single_gpu_ref(means, quats, scales, opacities, sh, sh_deg, cam, target_w):
    vm, Kmat, W, H = cam_to_viewmat_K(cam, target_w=target_w)
    tw, th_n = (W + 15) // 16, (H + 15) // 16
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    e0.record()
    radii, means2d, depths, conics, _ = gsplat.fully_fused_projection(
        means, None, quats, scales, vm[None], Kmat[None], W, H, packed=False
    )
    r0 = radii[0]
    vmask = (r0[:, 0] > 0) & (r0[:, 1] > 0) if r0.ndim == 2 else (r0 > 0)
    cam_pos = torch.from_numpy(np.array(cam["position"], dtype=np.float32)).cuda()
    dirs = means - cam_pos[None, :]
    dirs = dirs / torch.clamp(torch.linalg.norm(dirs, dim=-1, keepdim=True), min=1e-8)
    colors = torch.clamp(
        gsplat.spherical_harmonics(sh_deg, dirs[None], sh[None], masks=vmask[None])[0] + 0.5,
        min=0.0,
    )
    _, iid, fid = gsplat.isect_tiles(means2d, radii, depths, 16, tw, th_n)
    off = gsplat.isect_offset_encode(iid, 1, tw, th_n)
    ref_rgb, _ = gsplat.rasterize_to_pixels(means2d, conics, colors[None], opacities[None], W, H, 16, off, fid)
    e1.record()
    torch.cuda.synchronize()
    return ref_rgb[0].clamp(0.0, 1.0), W, H, float(e0.elapsed_time(e1))


def prepare_rank_partitions(means, quats, scales, opacities, sh, rank: int, N: int, M: int):
    """Build interleaved FlowGS, uniform Grendel-GS/LPT, and boundary-replicated RetinaGS local shards."""
    n_gauss = int(means.shape[0])
    means_np = means.cpu().numpy()
    scales_np = scales.cpu().numpy()

    s_flow_np, tree_flow, s2n_flow_np, kd_build_s = build_kdtree_microshards(means_np, M=M, N=N)
    s_sl_np, tree_sl, s2n_sl_np, _ = build_kdtree_microshards(means_np, M=N, N=N)
    aabbs_sl_np, g_off_sl_np, g_sh_sl_np, ret_dup = build_retinags_boundary_membership(
        means_np, scales_np, tree_sl, M=N, sigma_mult=3.33,
    )
    rng_u = np.random.default_rng(42)
    s_unif_np = (rng_u.permutation(n_gauss) % N).astype(np.int32)

    flow_owner = s2n_flow_np[s_flow_np]
    flow_idx = torch.from_numpy(np.where(flow_owner == rank)[0]).cuda()
    flow_lsh = torch.from_numpy(s_flow_np[flow_owner == rank]).cuda()

    unif_idx = torch.from_numpy(np.where(s_unif_np == rank)[0]).cuda()
    unif_lsh = torch.full((unif_idx.numel(),), rank, dtype=torch.int32, device="cuda")

    ret_counts = np.diff(g_off_sl_np)
    ret_g_rep = np.repeat(np.arange(n_gauss, dtype=np.int32), ret_counts)
    ret_own_mask = (s2n_sl_np[g_sh_sl_np] == rank)
    ret_my_g = np.unique(ret_g_rep[ret_own_mask])
    ret_idx = torch.from_numpy(ret_my_g).cuda()
    ret_g_map = np.full(n_gauss, -1, dtype=np.int32)
    ret_g_map[ret_my_g] = np.arange(len(ret_my_g), dtype=np.int32)
    ret_my_pairs_g = ret_g_map[ret_g_rep[ret_own_mask]]
    ret_my_pairs_s = g_sh_sl_np[ret_own_mask]
    ret_loc_cnts = np.bincount(ret_my_pairs_g, minlength=len(ret_my_g))
    ret_loc_off = np.zeros(len(ret_my_g) + 1, dtype=np.int64)
    ret_loc_off[1:] = np.cumsum(ret_loc_cnts)

    return {
        "kd_build_s": kd_build_s,
        "ret_dup": ret_dup,
        "flow": (flow_idx, flow_lsh, torch.from_numpy(s2n_flow_np).cuda(), tree_flow),
        "unif": (unif_idx, unif_lsh, torch.arange(N, dtype=torch.long, device="cuda"), None),
        "retina": (
            ret_idx,
            torch.zeros(ret_idx.numel(), dtype=torch.int32, device="cuda"),
            torch.from_numpy(s2n_sl_np).cuda(),
            tree_sl,
            torch.from_numpy(aabbs_sl_np).cuda(),
            torch.from_numpy(ret_loc_off).cuda(),
            torch.from_numpy(ret_my_pairs_s.astype(np.int32)).cuda(),
        ),
    }


def benchmark_concurrent_batch(
    ext,
    rank: int,
    N: int,
    M: int,
    local_means,
    local_quats,
    local_scales,
    local_opacities,
    local_sh,
    sh_deg: int,
    local_shards: torch.Tensor,
    shard_to_node: torch.Tensor,
    tree: dict | None,
    cams: list[dict],
    target_w: int,
    mode: str,
    W_stages: int,
    concurrent_k: int = 16,
    async_pipeline: bool = True,
    enable_skip: bool = True,
    enable_offload: bool = True,
    offload_frac: float = 0.05,
    beta: float = 0.25,
    gamma: float = 20.0,
    partition_policy: str = "count2d",
    retina_aabbs: torch.Tensor | None = None,
    retina_g_off: torch.Tensor | None = None,
    retina_g_sh: torch.Tensor | None = None,
) -> dict:
    """
    Execute true pipelined K-view concurrent multi-view batch serving across all N ranks
    (default K = 16 concurrent camera requests per batch).

    Unlike serial per-view execution, this engine uses dual CUDA streams (`stream_fe`, `stream_be`)
    and non-blocking `dist.all_to_all_single(..., async_op=True)` with zero inter-request barriers:
    request (k+1)'s GPU frontend projection, O(1) bbox-clamp selection, [z_L, z_U] interval split,
    and FP16 core pre-blending overlap directly with request k's in-flight Ethernet All-to-All
    exchange and GPU unified compositing.
    """
    n_cams = len(cams)
    if n_cams == 0 or concurrent_k <= 1:
        return {}
    dev = local_means.device
    stream_fe = torch.cuda.Stream(device=dev)
    stream_be = torch.cuda.Stream(device=dev)

    def _launch_request_frontend(cam_k: dict) -> dict:
        with torch.cuda.stream(stream_fe):
            pv = run_local_frontend(local_means, local_quats, local_scales, local_sh, sh_deg, cam_k, target_w)
            W, H, tw, th_n, ntiles = pv["W"], pv["H"], pv["tw"], pv["th_n"], pv["ntiles"]
            fid, itiles = pv["fid"], pv["itiles"]
            if retina_g_off is not None and retina_g_sh is not None:
                fid, itiles, g_sh = expand_retinags_intersections(fid, itiles, retina_g_off, retina_g_sh)
                rc_dict = {"shard_aabbs": retina_aabbs, "cam_params": pv["cam_params"]}
            else:
                g_sh = local_shards[fid.long()] if fid.numel() > 0 else torch.empty(0, dtype=torch.long, device=dev)
                rc_dict = None

            if tree is not None:
                bsp_ord = bsp_front_to_back_order(tree, pv["cam_pos_np"])
                bsp_rk_np = np.zeros(M, dtype=np.int32)
                for rki, sidi in enumerate(bsp_ord):
                    bsp_rk_np[sidi] = rki
                bsp_rank = torch.from_numpy(bsp_rk_np).to(dev)
            else:
                bsp_rank = torch.arange(M, dtype=torch.int32, device=dev)

        stream_fe.synchronize()
        tc_cpu = pv["tcounts"].float().cpu()
        dist.all_reduce(tc_cpu, op=dist.ReduceOp.SUM)
        tc_global = tc_cpu.numpy().astype(np.float64)

        if partition_policy == "static":
            own_np = static_grid_owners(th_n, tw, N)
        elif partition_policy == "lpt":
            own_np = lpt_tile_owners(tc_global, N)
        else:
            own_np = hybrid_2d_base_partition(tc_global.reshape(th_n, tw), N)
        tile_owner = torch.from_numpy(own_np).to(dev).long()

        with torch.cuda.stream(stream_fe):
            sel = select_hybrid_representation(
                fid, itiles, g_sh, shard_to_node, tile_owner,
                ntiles=ntiles, num_nodes=N, mode=mode,
                use_interval_split=(mode == "amortized"),
                patch_include_local=(rc_dict is not None),
                depths=pv["dep"], bsp_rank=bsp_rank,
                m2d=pv["m2d"], radii=pv["radii"], tw=tw, th=th_n,
            )
            icp = sel["isect_in_core_patch"]
            is_fb = sel["isect_is_fallback"]
            core_idx = torch.where(icp)[0]

        s_send_bufs, _ = pack_splat_stream_pinned(
            N, rank, tw, fid, itiles, g_sh, icp, sel["is_remote"], is_fb,
            tile_owner, pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"],
            stream_fe,
        )
        # Non-blocking splat All-to-All posted immediately while dense-core pre-blend runs
        s_work, s_recv_flat, _ = start_all_to_all_async(s_send_bufs, N)

        with torch.cuda.stream(stream_fe):
            if core_idx.numel() > 0:
                uniq_g, cpid = torch.unique(sel["patch_group_ids"][core_idx], return_inverse=True)
                n_p = int(uniq_g.numel())
                sp = torch.argsort(cpid, stable=True)
                sc_idx = core_idx[sp]
                p_sids = fid[sc_idx].to(torch.int32).contiguous()
                p_cnts = torch.bincount(cpid, minlength=n_p)
                p_offs = torch.zeros(n_p + 1, dtype=torch.int32, device=dev)
                p_offs[1:] = torch.cumsum(p_cnts, dim=0).to(torch.int32)
                first_orig = sc_idx[p_offs[:-1].long()]
                p_tids = itiles[first_orig].to(torch.int32).contiguous()
                p_shs = g_sh[first_orig].to(torch.int32).contiguous()
                p_deps = (
                    bsp_rank[p_shs.long()].to(torch.float32)
                    if rc_dict is not None
                    else pv["dep"][fid[first_orig].long()].contiguous()
                )
                p_rgba = torch.empty((n_p, 256, 4), dtype=torch.float16, device=dev)
                p_tmax = torch.empty(n_p, dtype=torch.float32, device=dev)
                p_tmean = torch.empty(n_p, dtype=torch.float32, device=dev)
                p_cyc = torch.empty(n_p, dtype=torch.int64, device=dev)
                if rc_dict is not None:
                    ext.launch_preblend_patches_retinags(
                        H, W, tw, p_tids, p_shs, p_offs, p_sids,
                        pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"],
                        rc_dict["shard_aabbs"], rc_dict["cam_params"],
                        p_rgba, p_tmax, p_tmean, p_cyc,
                    )
                    p_tx_mask = (tile_owner[p_tids.long()] != rank) & (p_tmean < 0.99999)
                else:
                    ext.launch_preblend_patches(
                        H, W, tw, p_tids, p_offs, p_sids,
                        pv["m2d"], pv["con"], pv["col"], local_opacities,
                        p_rgba, p_tmax, p_tmean, p_cyc,
                    )
                    p_tx_mask = (tile_owner[p_tids.long()] != rank)
            else:
                p_tids = torch.empty(0, dtype=torch.int32, device=dev)
                p_shs = torch.empty(0, dtype=torch.int32, device=dev)
                p_deps = torch.empty(0, dtype=torch.float32, device=dev)
                p_rgba = torch.empty((0, 256, 4), dtype=torch.float16, device=dev)
                p_tx_mask = torch.empty(0, dtype=torch.bool, device=dev)

        p_send_bufs, _ = pack_patch_stream_pinned(
            N, rank, tile_owner, p_tids, p_deps, p_shs, p_rgba, p_tx_mask, stream_fe,
        )
        p_work, p_recv_flat, _ = start_all_to_all_async(p_send_bufs, N)

        return {
            "W": W, "H": H, "tw": tw, "th_n": th_n, "ntiles": ntiles,
            "pv": pv, "fid": fid, "itiles": itiles, "g_sh": g_sh,
            "icp": icp, "is_remote": sel["is_remote"], "tile_owner": tile_owner,
            "s_work": s_work, "s_recv_flat": s_recv_flat,
            "p_work": p_work, "p_recv_flat": p_recv_flat,
            "p_tids": p_tids, "p_shs": p_shs, "p_deps": p_deps, "p_rgba": p_rgba,
        }

    def _finish_request_backend(req: dict) -> None:
        # Wait ONLY on this request's async network handles (no global barrier!)
        req["s_work"].wait()
        req["p_work"].wait()
        H, W, tw, ntiles = req["H"], req["W"], req["tw"], req["ntiles"]
        pv = req["pv"]
        tile_owner = req["tile_owner"]
        p_tids, p_shs, p_deps, p_rgba = req["p_tids"], req["p_shs"], req["p_deps"], req["p_rgba"]

        with torch.cuda.stream(stream_be):
            rem_m2d, rem_con, rem_col, rem_opac, rem_dep, rem_bbox, rem_sh_fb = unpack_splats_gpu(
                req["s_recv_flat"], dev, stream_be,
            )
            rem_ptids, rem_pdeps, rem_pshs, rem_prgba = unpack_patches_gpu(
                req["p_recv_flat"], dev, torch.float16, stream_be,
            )

            loc_p_mask = (tile_owner[p_tids.long()] == rank) if p_tids.numel() > 0 else torch.empty(0, dtype=torch.bool, device=dev)
            if p_tids.numel() > 0 and bool(loc_p_mask.any().item()):
                all_ptids = torch.cat([p_tids[loc_p_mask], rem_ptids], dim=0)
                all_pdeps = torch.cat([p_deps[loc_p_mask], rem_pdeps], dim=0)
                all_pshs = torch.cat([p_shs[loc_p_mask], rem_pshs], dim=0)
                all_prgba = torch.cat([p_rgba[loc_p_mask], rem_prgba], dim=0).contiguous()
            else:
                all_ptids, all_pdeps, all_pshs, all_prgba = rem_ptids, rem_pdeps, rem_pshs, rem_prgba

            patch_mask = None
            if all_ptids.numel() > 0 and mode == "amortized":
                patch_mask = torch.zeros(M * ntiles, dtype=torch.bool, device=dev)
                patch_mask[all_pshs.long().clamp(0, M - 1) * ntiles + all_ptids.long()] = True

            n_loc_g = local_means.shape[0]
            if rem_m2d.shape[0] > 0:
                u_m2d = torch.cat([pv["m2d"], rem_m2d], dim=0).contiguous()
                u_con = torch.cat([pv["con"], rem_con], dim=0).contiguous()
                u_col = torch.cat([pv["col"], rem_col], dim=0).contiguous()
                u_opac = torch.cat([local_opacities, rem_opac], dim=0).contiguous()
                u_dep = torch.cat([pv["dep"], rem_dep], dim=0).contiguous()
            else:
                u_m2d, u_con, u_col, u_opac, u_dep = pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"]

            loc_s_mask = (tile_owner[req["itiles"]] == rank) & (~req["icp"])
            loc_s_tiles = req["itiles"][loc_s_mask].long()
            loc_s_toks = req["fid"][loc_s_mask].to(torch.int32)
            rem_s_tiles, rem_s_toks = expand_remote_splats_with_dedup(
                rem_bbox, rem_sh_fb, tile_owner, rank, tw, ntiles, M, patch_mask, n_loc_g,
            )
            s_tiles = torch.cat([loc_s_tiles, rem_s_tiles], dim=0)
            s_toks = torch.cat([loc_s_toks, rem_s_toks], dim=0)
            s_deps = u_dep[s_toks.long()] if s_toks.numel() > 0 else torch.empty(0, dtype=torch.float32, device=dev)

            n_all_p = int(all_ptids.numel())
            if n_all_p > 0:
                p_toks = (torch.arange(n_all_p, dtype=torch.int64, device=dev) | 0x80000000).to(torch.int32)
                all_tiles = torch.cat([s_tiles, all_ptids.long()], dim=0)
                all_toks = torch.cat([s_toks, p_toks], dim=0)
                if mode == "patch_only":
                    sort_keys = (all_tiles << 32) | torch.cat([torch.zeros_like(s_tiles), all_pdeps.long()], dim=0)
                else:
                    all_deps = torch.cat([s_deps, all_pdeps], dim=0)
                    dep_u32 = all_deps.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                    sort_keys = (all_tiles << 32) | dep_u32
            else:
                all_tiles, all_toks = s_tiles, s_toks
                dep_u32 = s_deps.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                sort_keys = (all_tiles << 32) | dep_u32

            if all_tiles.numel() > 0:
                ord_t = torch.argsort(sort_keys, stable=True)
                st_toks = all_toks[ord_t].contiguous()
                tcnt = torch.bincount(all_tiles[ord_t], minlength=ntiles)
            else:
                st_toks = torch.empty(0, dtype=torch.int32, device=dev)
                tcnt = torch.zeros(ntiles, dtype=torch.long, device=dev)
            toff = torch.zeros(ntiles + 1, dtype=torch.int32, device=dev)
            toff[1:] = torch.cumsum(tcnt, dim=0).to(torch.int32)

            state_rgba = torch.zeros((H, W, 4), dtype=torch.float32, device=dev)
            out_rgb = torch.zeros((H, W, 3), dtype=torch.float32, device=dev)
            t_tmax = torch.empty(ntiles, dtype=torch.float32, device=dev)
            t_cyc = torch.empty(ntiles, dtype=torch.int64, device=dev)
            ext.launch_unified_hybrid_compositor(
                H, W, req["th_n"], tw, 1,
                toff, st_toks, u_m2d, u_con, u_col, u_opac,
                all_prgba, state_rgba, out_rgb, t_tmax, t_cyc,
            )

    batch_ms_list = []
    req_lat_all = []
    num_batches = max(1, min(n_cams, 6))
    for b_idx in range(num_batches):
        batch_cams = [cams[(b_idx + k) % n_cams] for k in range(concurrent_k)]
        torch.cuda.synchronize()
        dist.barrier()
        t_b0 = time.perf_counter()

        # Overlapped request pipeline: request k+1 frontend overlaps with request k Ethernet & backend
        inflight = _launch_request_frontend(batch_cams[0])
        for k in range(1, len(batch_cams)):
            next_req = _launch_request_frontend(batch_cams[k])
            _finish_request_backend(inflight)
            stream_be.synchronize()
            req_lat_all.append((time.perf_counter() - t_b0) * 1000.0)
            inflight = next_req
        _finish_request_backend(inflight)
        stream_be.synchronize()
        req_lat_all.append((time.perf_counter() - t_b0) * 1000.0)

        dist.barrier()
        batch_ms_list.append((time.perf_counter() - t_b0) * 1000.0)

    med_b = float(np.median(batch_ms_list))
    return {
        "concurrent_k": int(concurrent_k),
        "pipelined_overlap": True,
        "batch_med_ms": med_b,
        "batch_p95_ms": float(np.percentile(batch_ms_list, 95)),
        "req_p95_ms": float(np.percentile(req_lat_all, 95)),
        "agg_fps": float(concurrent_k * 1000.0 / max(1e-6, med_b)),
    }


def make_synthetic_scene(num_gaussians: int = 120000, seed: int = 42):
    """Self-contained synthetic 3DGS scene + camera views for dataset-free kick-the-tires verification."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    means = (torch.rand((num_gaussians, 3), generator=g, device="cuda") * 2.0 - 1.0) * 3.0
    means[:, 2] += 6.0  # place cloud in front of camera
    quats = torch.zeros((num_gaussians, 4), device="cuda")
    quats[:, 0] = 1.0
    scales = torch.full((num_gaussians, 3), 0.035, device="cuda")
    opacities = torch.rand((num_gaussians,), generator=g, device="cuda") * 0.45 + 0.25
    sh = torch.rand((num_gaussians, 1, 3), generator=g, device="cuda") * 0.8
    views = []
    for k in range(4):
        ang = k * 0.08
        cam = {
            "img_name": f"synthetic_{k:02d}",
            "width": 640, "height": 360,
            "fx": 500.0, "fy": 500.0,
            "position": [math.sin(ang) * 0.4, 0.0, 0.0],
            "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        views.append((cam, None))
    return means, quats, scales, opacities, sh, views


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "stump", "treehill", "flowers", "drjohnson"])
    p.add_argument("--max_views", type=int, default=0)
    p.add_argument("--target_w", type=int, default=1920)
    p.add_argument("--M", type=int, default=128)
    p.add_argument("--W", type=int, default=4)
    p.add_argument("--offload_frac", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.25)
    p.add_argument("--gamma", type=float, default=20.0)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--concurrent_views", type=int, default=1, help="Set K=16 for pipelined concurrent multi-view batch serving")
    p.add_argument("--ablation", action="store_true", help="Also run full 5-step decoupled ablation & audits")
    p.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic 3DGS cloud without external datasets")
    p.add_argument("--out", default="results/cluster_distributed.json")
    args = p.parse_args()

    rank, N = init_distributed()
    ext = load_flowgs_ext()
    lpips_eval = None if args.synthetic else (LPIPSEvaluator() if rank == 0 else None)
    data_root = Path(args.data_root)
    results = {"world_size": N, "config": vars(args), "scenes": {}}
    scene_list = ["synthetic"] if args.synthetic else args.scenes

    for scene in scene_list:
        if args.synthetic:
            means, quats, scales, opacities, sh, views = make_synthetic_scene()
            if args.max_views > 0:
                views = views[:args.max_views]
            target_w = min(args.target_w, 640)
        else:
            sdir = data_root / scene
            means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"))
            views = load_test_views(sdir, max_views=args.max_views if args.max_views > 0 else None)
            target_w = args.target_w
        sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1
        parts = prepare_rank_partitions(means, quats, scales, opacities, sh, rank, N, args.M)
        f_idx, f_lsh, f_s2n, f_tree = parts["flow"]
        u_idx, u_lsh, u_s2n, _ = parts["unif"]
        r_idx, r_lsh, r_s2n, r_tree, r_aabbs, r_off, r_sh = parts["retina"]

        scene_rows = []
        prev_hist_cyc = None

        for vi, (cam, gt_path) in enumerate(views):
            ref_img, gt_img, single_ms = None, None, 0.0
            if rank == 0:
                ref_img, W_ref, H_ref, single_ms = render_single_gpu_ref(
                    means, quats, scales, opacities, sh, sh_deg, cam, target_w,
                )
                gt_img = load_gt_tensor(gt_path, W_ref, H_ref) if gt_path is not None else ref_img
            dist.barrier()

            row = {"view_idx": vi, "img_name": cam.get("img_name", str(vi)), "single_orin_ms": single_ms}
            row["grendel_hist"], _, prev_hist_cyc = benchmark_distributed_view(
                ext, rank, N, N,
                means[u_idx], quats[u_idx], scales[u_idx], opacities[u_idx].contiguous(), sh[u_idx],
                sh_deg, u_lsh, u_s2n, None, cam, target_w,
                "splat_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                trials=args.trials, partition_policy="hist2d", prev_tile_cyc=prev_hist_cyc,
                gt_img=gt_img, ref_img=ref_img, lpips_eval=lpips_eval,
            )
            row["grendel"], _, _ = benchmark_distributed_view(
                ext, rank, N, N,
                means[u_idx], quats[u_idx], scales[u_idx], opacities[u_idx].contiguous(), sh[u_idx],
                sh_deg, u_lsh, u_s2n, None, cam, target_w,
                "splat_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                trials=args.trials, partition_policy="count2d",
                gt_img=gt_img, ref_img=ref_img,
            )
            row["lpt"], _, _ = benchmark_distributed_view(
                ext, rank, N, N,
                means[u_idx], quats[u_idx], scales[u_idx], opacities[u_idx].contiguous(), sh[u_idx],
                sh_deg, u_lsh, u_s2n, None, cam, target_w,
                "splat_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                trials=args.trials, partition_policy="lpt",
                gt_img=gt_img, ref_img=ref_img,
            )
            row["retinags"], _, _ = benchmark_distributed_view(
                ext, rank, N, N,
                means[r_idx], quats[r_idx], scales[r_idx], opacities[r_idx].contiguous(), sh[r_idx],
                sh_deg, r_lsh, r_s2n, r_tree, cam, target_w,
                "patch_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                trials=args.trials, partition_policy="static",
                retina_aabbs=r_aabbs, retina_g_off=r_off, retina_g_sh=r_sh,
                gt_img=gt_img, ref_img=ref_img, lpips_eval=lpips_eval,
            )
            row["flowgs"], rgb_fg, _ = benchmark_distributed_view(
                ext, rank, N, args.M,
                means[f_idx], quats[f_idx], scales[f_idx], opacities[f_idx].contiguous(), sh[f_idx],
                sh_deg, f_lsh, f_s2n, f_tree, cam, target_w,
                "amortized", args.W, async_pipeline=True, enable_skip=True, enable_offload=True,
                patch_first=True, offload_frac=args.offload_frac, beta=args.beta, gamma=args.gamma,
                trials=args.trials, partition_policy="count2d",
                gt_img=gt_img, ref_img=ref_img, lpips_eval=lpips_eval,
            )
            if args.ablation:
                for ab_name, ab_mode, ab_W, ab_ap, ab_sk, ab_of, ab_pf in [
                    ("b0_interleave", "splat_only", 1,      False, False, False, True),
                    ("m1_raw",        "raw_count",  1,      False, False, False, True),
                    ("m1_amort",      "amortized",  1,      False, False, False, True),
                    ("m1_pipe",       "amortized",  args.W, True,  False, False, True),
                    ("m2_skip",       "amortized",  args.W, True,  True,  False, True),
                    ("m2_agnostic",   "amortized",  args.W, True,  True,  True,  False),
                ]:
                    row[ab_name], _, _ = benchmark_distributed_view(
                        ext, rank, N, args.M,
                        means[f_idx], quats[f_idx], scales[f_idx], opacities[f_idx].contiguous(), sh[f_idx],
                        sh_deg, f_lsh, f_s2n, f_tree, cam, target_w,
                        ab_mode, ab_W, async_pipeline=ab_ap, enable_skip=ab_sk, enable_offload=ab_of,
                        patch_first=ab_pf, offload_frac=args.offload_frac, beta=args.beta, gamma=args.gamma,
                        trials=args.trials, partition_policy="count2d",
                        gt_img=gt_img, ref_img=ref_img,
                    )
            scene_rows.append(row)
            if rank == 0:
                print(
                    f"[{scene} {vi+1:2d}/{len(views)}] "
                    f"FlowGS={row['flowgs']['med_ms']:5.2f}ms ({row['flowgs']['total_bytes_mb']:4.1f}MB, "
                    f"GT={row['flowgs'].get('psnr_gt',0):.2f}dB, vsRef={row['flowgs'].get('psnr_vs_ref',0):.2f}dB) | "
                    f"Grendel={row['grendel_hist']['med_ms']:5.2f}ms | Retina={row['retinags']['med_ms']:5.2f}ms",
                    flush=True,
                )
        conc_out = {}
        if args.concurrent_views > 1:
            all_cams = [c for c, _ in views]
            conc_out["flowgs"] = benchmark_concurrent_batch(
                ext, rank, N, args.M,
                means[f_idx], quats[f_idx], scales[f_idx], opacities[f_idx].contiguous(), sh[f_idx],
                sh_deg, f_lsh, f_s2n, f_tree, all_cams, target_w,
                "amortized", args.W, concurrent_k=args.concurrent_views,
                async_pipeline=True, enable_skip=True, enable_offload=True,
                offload_frac=args.offload_frac, beta=args.beta, gamma=args.gamma,
            )
            conc_out["grendel_hist"] = benchmark_concurrent_batch(
                ext, rank, N, N,
                means[u_idx], quats[u_idx], scales[u_idx], opacities[u_idx].contiguous(), sh[u_idx],
                sh_deg, u_lsh, u_s2n, None, all_cams, target_w,
                "splat_only", 1, concurrent_k=args.concurrent_views,
                async_pipeline=False, enable_skip=False, enable_offload=False, partition_policy="hist2d",
            )
            conc_out["lpt"] = benchmark_concurrent_batch(
                ext, rank, N, N,
                means[u_idx], quats[u_idx], scales[u_idx], opacities[u_idx].contiguous(), sh[u_idx],
                sh_deg, u_lsh, u_s2n, None, all_cams, target_w,
                "splat_only", 1, concurrent_k=args.concurrent_views,
                async_pipeline=False, enable_skip=False, enable_offload=False, partition_policy="lpt",
            )
            conc_out["retinags"] = benchmark_concurrent_batch(
                ext, rank, N, N,
                means[r_idx], quats[r_idx], scales[r_idx], opacities[r_idx].contiguous(), sh[r_idx],
                sh_deg, r_lsh, r_s2n, r_tree, all_cams, target_w,
                "patch_only", 1, concurrent_k=args.concurrent_views,
                async_pipeline=False, enable_skip=False, enable_offload=False, partition_policy="static",
                retina_aabbs=r_aabbs, retina_g_off=r_off, retina_g_sh=r_sh,
            )
        results["scenes"][scene] = {
            "num_gaussians": int(means.shape[0]),
            "kd_build_time_s": parts["kd_build_s"],
            "retinags_boundary_dup_factor": parts["ret_dup"],
            "concurrent": conc_out,
            "views": scene_rows,
        }

    if rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"[DONE] Saved {N}-node async distributed results to {out_p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
