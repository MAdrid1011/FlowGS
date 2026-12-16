#!/usr/bin/env python3
"""
FlowGS Multi-Node Distributed 3DGS Rendering Runtime & Evaluation Driver.

Launches via `torchrun` across N Ethernet-connected GPUs (e.g., 16-node Jetson AGX Orin 10GbE):
  torchrun --nnodes=16 --nproc_per_node=1 --node_rank=$RANK \
           --master_addr=$MASTER_IP --master_port=29500 \
           benchmarks/run_cluster_distributed.py --data_root $FLOWGS_DATA_ROOT

True asynchronous multi-node execution semantics:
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
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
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
from flowgs.amortized_selector import (
    select_hybrid_representation,
    extract_candidate_depth_intervals,
    compute_global_excl_bounds,
)
from flowgs.metrics import concurrent_summary
from flowgs.routing import predict_far_counts, attach_far_counts, split_far_counts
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


def stream_context(stream):
    return nullcontext() if stream is None else torch.cuda.stream(stream)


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
    import gsplat
    vm, Kmat, W, H = cam_to_viewmat_K(cam, target_w=target_w)
    tw, th_n = (W + 15) // 16, (H + 15) // 16
    if tw > 256 or th_n > 256 or tw * th_n > 65535:
        raise ValueError("Tile grid exceeds the uint8 bbox or uint16 route format")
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
    if dev.type == "cuda":
        stream_comm.wait_stream(torch.cuda.current_stream(dev))
    with stream_context(stream_comm):
        rem_s = is_remote & (~icp)
        if not bool(rem_s.any().item()):
            return [torch.empty(0, dtype=torch.uint8) for _ in range(N)], 0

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
        pinned = torch.empty((n_tot, SPLAT_WIRE_BYTES), dtype=torch.uint8, pin_memory=dev.type == "cuda")
        pinned.copy_(recs_u8_gpu, non_blocking=True)
        dst_cnts = torch.bincount(all_dsts, minlength=N).cpu().numpy()

    if stream_comm is not None:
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
    with stream_context(stream_pb):
        if p_tids.numel() == 0 or not bool(p_tx_mask.any().item()):
            return [torch.empty(0, dtype=torch.uint8) for _ in range(N)], 0

    dev = p_tids.device
    elem_bytes = 4 if p_rgba.dtype == torch.float32 else 2
    p_data_bytes = 256 * 4 * elem_bytes
    rec_bytes = PATCH_HDR_BYTES + p_data_bytes

    with stream_context(stream_pb):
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
        pinned = torch.empty((n_tx, rec_bytes), dtype=torch.uint8, pin_memory=dev.type == "cuda")
        pinned.copy_(packed_gpu, non_blocking=True)
        p_cnts = torch.bincount(p_dst, minlength=N).cpu().numpy()

    if stream_pb is not None:
        stream_pb.synchronize()
    send_bufs: list[torch.Tensor] = []
    wire_bytes = 0
    off_p = 0
    for d in range(N):
        cnt = int(p_cnts[d])
        if cnt > 0 and d != rank:
            buf = pinned[off_p:off_p + cnt].reshape(-1)
            send_bufs.append(buf)
            wire_bytes += int(buf.numel())  # exact sent wire bytes: cnt * (PATCH_HDR_BYTES + p_data_bytes)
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
    with stream_context(stream):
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
    with stream_context(stream):
        raw_gpu = recv_flat.reshape(np_cnt, rec_bytes).to(dev, non_blocking=True)
        hdr_gpu = raw_gpu[:, :PATCH_HDR_BYTES].contiguous().view(torch.int32)
        dat_gpu = raw_gpu[:, PATCH_HDR_BYTES:].contiguous().view(patch_dtype).reshape(np_cnt, 256, 4)
        return (
            hdr_gpu[:, 0].contiguous(),
            hdr_gpu[:, 1].contiguous().view(torch.float32),
            hdr_gpu[:, 2].contiguous(),
            dat_gpu,
        )


def sync_candidate_intervals_owner_routed(
    gt: torch.Tensor,
    gsh: torch.Tensor,
    zL: torch.Tensor,
    zU: torch.Tensor,
    tile_owner: torch.Tensor,
    bsp_rank: torch.Tensor | None,
    ntiles: int,
    rank: int,
    N: int,
    dev: torch.device,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None, int]:
    """
    Owner-routed 1-copy cross-rank synchronization of sparse candidate partial-tile depth intervals
    `(tile_id: i32, shard_id: i32, z_L: f32, z_U: f32)`.

    Zero (N-1) broadcast replication:
      1) Forward pass: each rank sends each remote candidate ONLY to its single destination tile
         owner `dst = tile_owner[gt]` (16 B per remote candidate; 0 B for locally owned tiles).
      2) Owner reduction: each owner combines its local + received candidates for its owned tiles
         and runs `compute_global_excl_bounds` over all N source nodes' shards.
      3) Reply pass: each owner returns ONLY `(excl_pref_zU: f32, excl_suff_zL: f32)` (8 B per
         remote candidate) back to the exact source rank in matching order.

    Returns `(precomputed_excl_bounds = (keys_sorted, excl_pref_zU, excl_suff_zL), exact_wire_bytes)`
    where `exact_wire_bytes = fwd_sent_bytes + rev_sent_bytes` (24 B per remote candidate total).
    """
    n_loc = int(gt.numel())
    if n_loc > 0:
        gt_l = gt.long()
        gsh_l = gsh.long()
        dst_all = tile_owner[gt_l].long()
        loc_own_mask = (dst_all == rank)
        rem_mask = ~loc_own_mask
    else:
        gt_l = torch.empty(0, dtype=torch.long, device=dev)
        gsh_l = torch.empty(0, dtype=torch.long, device=dev)
        dst_all = torch.empty(0, dtype=torch.long, device=dev)
        loc_own_mask = torch.empty(0, dtype=torch.bool, device=dev)
        rem_mask = torch.empty(0, dtype=torch.bool, device=dev)

    # 1) Forward 1-copy send routed strictly to `dst = tile_owner[gt]` (16 B/remote candidate)
    fwd_send: list[torch.Tensor] = [torch.empty(0, dtype=torch.uint8) for _ in range(N)]
    rem_keys_by_dst: list[torch.Tensor] = [torch.empty(0, dtype=torch.long, device=dev) for _ in range(N)]
    fwd_wire_bytes = 0
    if bool(rem_mask.any().item()):
        r_gt = gt[rem_mask].to(torch.int32)
        r_gsh = gsh[rem_mask].to(torch.int32)
        r_zL = zL[rem_mask].float()
        r_zU = zU[rem_mask].float()
        r_dst = dst_all[rem_mask]
        ord_d = torch.argsort(r_dst, stable=True)
        r_gt, r_gsh, r_zL, r_zU, r_dst = r_gt[ord_d], r_gsh[ord_d], r_zL[ord_d], r_zU[ord_d], r_dst[ord_d]
        rec = torch.empty((r_gt.numel(), 4), dtype=torch.float32, device=dev)
        rec[:, 0] = r_gt.view(torch.float32)
        rec[:, 1] = r_gsh.view(torch.float32)
        rec[:, 2] = r_zL
        rec[:, 3] = r_zU
        rec_cpu = rec.contiguous().view(torch.uint8).reshape(r_gt.numel(), 16).cpu()
        cnts = torch.bincount(r_dst, minlength=N).cpu().numpy()
        off = 0
        for d in range(N):
            c = int(cnts[d])
            if c > 0 and d != rank:
                buf = rec_cpu[off:off + c].reshape(-1).contiguous()
                fwd_send[d] = buf
                fwd_wire_bytes += int(buf.numel())
                rem_keys_by_dst[d] = r_gt[off:off + c].long() * 65536 + r_gsh[off:off + c].long()
            off += c

    f_work, f_recv, f_lens = start_all_to_all_async(fwd_send, N)
    f_work.wait()

    # 2) Owner computes exact global exclusive bounds for all tiles it owns across all N ranks
    own_gt_parts, own_gsh_parts, own_zL_parts, own_zU_parts = [], [], [], []
    if bool(loc_own_mask.any().item()):
        own_gt_parts.append(gt[loc_own_mask].to(torch.int32))
        own_gsh_parts.append(gsh[loc_own_mask].to(torch.int32))
        own_zL_parts.append(zL[loc_own_mask].float())
        own_zU_parts.append(zU[loc_own_mask].float())

    src_slices: list[tuple[int, int, int]] = []  # (src_rank, start_idx, count) into received records
    n_frecv = int(f_recv.numel()) // 16
    if n_frecv > 0:
        f_gpu = f_recv.view(torch.float32).reshape(n_frecv, 4).to(dev)
        f_gt = f_gpu[:, 0].contiguous().view(torch.int32)
        f_gsh = f_gpu[:, 1].contiguous().view(torch.int32)
        f_zL = f_gpu[:, 2].contiguous()
        f_zU = f_gpu[:, 3].contiguous()
        own_gt_parts.append(f_gt)
        own_gsh_parts.append(f_gsh)
        own_zL_parts.append(f_zL)
        own_zU_parts.append(f_zU)
        pos_s = 0
        for src_r, ln in enumerate(f_lens):
            c = ln // 16
            if c > 0 and src_r != rank:
                src_slices.append((src_r, pos_s, c))
            pos_s += c

    rev_send: list[torch.Tensor] = [torch.empty(0, dtype=torch.uint8) for _ in range(N)]
    rev_wire_bytes = 0
    loc_keys_out = torch.empty(0, dtype=torch.long, device=dev)
    loc_pref_out = torch.empty(0, dtype=torch.float32, device=dev)
    loc_suff_out = torch.empty(0, dtype=torch.float32, device=dev)

    if own_gt_parts:
        all_gt = torch.cat(own_gt_parts, dim=0)
        all_gsh = torch.cat(own_gsh_parts, dim=0)
        all_zL = torch.cat(own_zL_parts, dim=0)
        all_zU = torch.cat(own_zU_parts, dim=0)
        k_own, pref_own, suff_own, _ = compute_global_excl_bounds(all_gt, all_gsh, all_zL, all_zU, bsp_rank, ntiles)

        if bool(loc_own_mask.any().item()):
            lk = gt_l[loc_own_mask] * 65536 + gsh_l[loc_own_mask]
            lpos = torch.searchsorted(k_own, lk).clamp(0, max(0, k_own.numel() - 1))
            loc_keys_out = lk
            loc_pref_out = pref_own[lpos]
            loc_suff_out = suff_own[lpos]

        # 3) Reply 1-copy (excl_pref_zU, excl_suff_zL) (8 B/remote candidate) ONLY to each sender rank
        if src_slices:
            f_keys_all = f_gt.long() * 65536 + f_gsh.long()
            f_pos = torch.searchsorted(k_own, f_keys_all).clamp(0, max(0, k_own.numel() - 1))
            rep_pair = torch.stack([pref_own[f_pos], suff_own[f_pos]], dim=1).contiguous().view(torch.uint8).cpu()
            for src_r, pos_s, c in src_slices:
                buf = rep_pair[pos_s:pos_s + c].reshape(-1).contiguous()
                rev_send[src_r] = buf
                rev_wire_bytes += int(buf.numel())

    r_work, r_recv, r_lens = start_all_to_all_async(rev_send, N)
    r_work.wait()

    # Combine locally owned bounds + received remote bounds into one sorted lookup table
    out_k_parts = [loc_keys_out] if loc_keys_out.numel() > 0 else []
    out_p_parts = [loc_pref_out] if loc_pref_out.numel() > 0 else []
    out_s_parts = [loc_suff_out] if loc_suff_out.numel() > 0 else []
    if int(r_recv.numel()) > 0:
        r_gpu = r_recv.view(torch.float32).reshape(-1, 2).to(dev)
        pos_r = 0
        for d, ln in enumerate(r_lens):
            c = ln // 8
            if c > 0 and d != rank:
                out_k_parts.append(rem_keys_by_dst[d])
                out_p_parts.append(r_gpu[pos_r:pos_r + c, 0])
                out_s_parts.append(r_gpu[pos_r:pos_r + c, 1])
            pos_r += c

    exact_wire_bytes = fwd_wire_bytes + rev_wire_bytes
    if not out_k_parts:
        return None, exact_wire_bytes
    all_k = torch.cat(out_k_parts, dim=0)
    all_p = torch.cat(out_p_parts, dim=0)
    all_s = torch.cat(out_s_parts, dim=0)
    k_ord = torch.argsort(all_k)
    return (all_k[k_ord], all_p[k_ord], all_s[k_ord]), exact_wire_bytes


def build_bitpacked_patch_mask(
    all_ptids: torch.Tensor, all_pshs: torch.Tensor, ntiles: int, M: int, dev: torch.device
) -> torch.Tensor:
    """Build true 1-bit bit-packed `M_patch[tau, m]` mask of shape `[ntiles, ceil(M/8)]` uint8."""
    n_bytes_per_tile = (M + 7) // 8
    mask_i32 = torch.zeros(ntiles * n_bytes_per_tile, dtype=torch.int32, device=dev)
    if all_ptids.numel() > 0:
        t_l = all_ptids.long().clamp(0, ntiles - 1)
        s_l = all_pshs.long().clamp(0, M - 1)
        # Deduplicate (tile, shard) pairs so adding 1 << (sh & 7) is race-free bitwise OR
        uniq_ts = torch.unique(t_l * M + s_l)
        ut = uniq_ts // M
        us = uniq_ts % M
        flat_byte = ut * n_bytes_per_tile + (us >> 3)
        bit_val = (1 << (us & 7)).to(torch.int32)
        mask_i32.index_add_(0, flat_byte, bit_val)
    return mask_i32.clamp(0, 255).to(torch.uint8).reshape(ntiles, n_bytes_per_tile)


def pack_stage0_sync_compact(
    rank: int,
    N: int,
    ntiles: int,
    own_base_np: np.ndarray,
    w0_tmax_loc: np.ndarray,
    w0_cyc_loc: np.ndarray,
    w0_tok_loc: np.ndarray,
    rem_s_est: np.ndarray,
    rem_p_est: np.ndarray,
    t_rast_w0_ms: float,
    eff_bw_gbps: float,
    offload_frac: float,
    beta: float,
    gamma: float,
    rx_splats: np.ndarray | None = None,
    patch_first: bool = True,
) -> torch.Tensor:
    """
    Pack Sec. 5.2 compact Stage-0 control payload into one uint8/int32-aligned buffer for
    a single hidden `dist.all_reduce(SUM, async_op=True)` overlapped with Stage 1:
      - `[0 : skip_bytes]`: 1-bit per-tile skip bitmap (`T_max <= 1e-4`), set by tile's home rank.
      - Per-stage per-node `(pred_gpu_us, rem_rx_us)` int32 microseconds (`8 * n_far` B/node).
      - Top-`k_per_rank` straggler candidate slots (`(1 + n_far) * 2` B/candidate):
        `u16[0] = tile_id + 1`, `u16[1 + s] = (min(15, patch_cnt_s) << 12) | q_8us_s`.
    Supports both 1D aggregate inputs (`n_far = 1`) and 2D per-stage inputs (`n_far = W - 2`).
    """
    skip_bytes = math.ceil(ntiles / 8.0)
    k_budget = int(round(ntiles * offload_frac))
    k_per_rank = math.ceil(k_budget / float(N))
    k_slots = k_per_rank * N

    rem_s_arr = np.asarray(rem_s_est, dtype=np.float64)
    rem_p_arr = np.asarray(rem_p_est, dtype=np.float64)
    per_stage = rem_s_arr.ndim == 2
    n_far = rem_s_arr.shape[1] if per_stage else 1
    if not per_stage:
        rem_s_2d = rem_s_arr[:, None]
        rem_p_2d = rem_p_arr[:, None]
        rx_s_2d = rem_s_2d if rx_splats is None else np.asarray(rx_splats, dtype=np.float64)[:, None]
    else:
        rem_s_2d = rem_s_arr
        rem_p_2d = rem_p_arr
        rx_s_2d = rem_s_2d if rx_splats is None else np.asarray(rx_splats, dtype=np.float64)

    # 1) Exact 1-bit skip bitmap for rank's owned home tiles
    my_tiles = np.where(own_base_np == rank)[0]
    skip_u8 = np.zeros(skip_bytes, dtype=np.uint8)
    dead_my = my_tiles[w0_tmax_loc[my_tiles] <= 1e-4]
    if len(dead_my) > 0:
        np.bitwise_or.at(skip_u8, dead_my >> 3, (1 << (dead_my & 7)).astype(np.uint8))

    # 2) Home-rank Stage-0 load prediction per far stage + measured cycle-to-ms & RX ms conversion
    my_cyc_sum = float(w0_cyc_loc[my_tiles].sum())
    ms_per_cyc = (t_rast_w0_ms / max(my_cyc_sum, 1.0)) if my_cyc_sum > 0.0 else 1e-7
    eff_bytes_per_ms = (eff_bw_gbps * 1e9 / 8.0) / 1e3
    pred_gpu_2d = np.zeros((ntiles, n_far), dtype=np.float64)
    rem_rx_2d = np.zeros((ntiles, n_far), dtype=np.float64)
    for s in range(n_far):
        pred_cyc_s, _ = predict_remaining_load(
            w0_tmax_loc, rem_s_2d[:, s], rem_p_2d[:, s], w0_cyc_loc, w0_tok_loc,
            beta=beta, gamma=gamma, eps=1e-4,
        )
        pred_gpu_2d[:, s] = pred_cyc_s * ms_per_cyc
        rem_rx_2d[:, s] = (rx_s_2d[:, s] * 48.0 + rem_p_2d[:, s] * 2060.0) / max(eff_bytes_per_ms, 1.0)

    alive_my = my_tiles[w0_tmax_loc[my_tiles] > 1e-4]
    node_pair = np.zeros((N, n_far, 2), dtype=np.float32)
    if len(alive_my) > 0:
        for s in range(n_far):
            node_pair[rank, s, 0] = float(pred_gpu_2d[alive_my, s].sum())
            node_pair[rank, s, 1] = float(rem_rx_2d[alive_my, s].sum())

    # 3) Top-k_per_rank straggler candidate records (`1 + n_far` uint16 per slot)
    slot_u16_w = 1 + n_far
    cand_u16 = np.zeros((k_slots, slot_u16_w), dtype=np.uint16)
    if k_per_rank and len(alive_my) > 0:
        joint_2d = pred_gpu_2d[alive_my] + rem_rx_2d[alive_my]
        joint_tot = joint_2d.sum(axis=1)
        p_2d = rem_p_2d[alive_my]
        p_tot = p_2d.sum(axis=1)
        has_p = p_tot > 0
        eligible = np.flatnonzero(has_p if patch_first else (joint_tot > 0))
        if patch_first and len(eligible) > 0:
            p_share = np.clip(
                (p_tot * 2060.0 / max(eff_bytes_per_ms, 1.0)) / np.maximum(rem_rx_2d[alive_my].sum(axis=1), 1e-6),
                0.0, 1.0,
            )
            score = joint_tot * (1.0 + 3.0 * p_share)
        else:
            score = joint_tot
        top_ord = eligible[np.argsort(-score[eligible], kind="stable")[:k_per_rank]]
        slot0 = rank * k_per_rank
        for j, idx_m in enumerate(top_ord):
            tid = int(alive_my[idx_m])
            cand_u16[slot0 + j, 0] = np.uint16(tid + 1)
            for s in range(n_far):
                js = float(joint_2d[idx_m, s])
                q_8us = int(np.clip(round(js * 1000.0 / 8.0), 1 if js > 0 else 0, 4095))
                q_p = int(np.clip(round(float(p_2d[idx_m, s])), 0, 15))
                cand_u16[slot0 + j, 1 + s] = np.uint16((q_p << 12) | q_8us)

    # Disjoint skip bits and candidate slots share a single int32 SUM with node loads in microseconds.
    skip_pad = ((skip_bytes + 3) // 4) * 4
    skip_i32 = np.zeros(skip_pad // 4, dtype=np.int32)
    skip_i32.view(np.uint8)[:skip_bytes] = skip_u8
    node_us_i32 = np.round(node_pair.reshape(-1) * 1000.0).astype(np.int32)
    cand_flat_u16 = cand_u16.reshape(-1)
    if cand_flat_u16.size % 2 == 1:
        cand_flat_u16 = np.concatenate([cand_flat_u16, np.zeros(1, dtype=np.uint16)])
    cand_i32 = cand_flat_u16.view(np.int32)
    flat_i32 = np.concatenate([skip_i32, node_us_i32, cand_i32])
    return torch.from_numpy(flat_i32.copy())


def unpack_stage0_sync_compact(
    sync_i32: torch.Tensor,
    N: int,
    ntiles: int,
    own_base_np: np.ndarray,
    offload_frac: float,
    *,
    n_far: int = 1,
    candidate_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack the compact Stage-0 sync buffer into skip_bitmap and per-stage (or 1D) ms/patch arrays."""
    skip_bytes = math.ceil(ntiles / 8.0)
    skip_pad = ((skip_bytes + 3) // 4) * 4
    n_skip_i32 = skip_pad // 4
    k_budget = int(round(ntiles * offload_frac))
    k_per_rank = math.ceil(k_budget / float(N))
    k_slots = k_per_rank * N

    arr = sync_i32.numpy()
    skip_u8 = arr[:n_skip_i32].view(np.uint8)[:skip_bytes]
    tile_ids = np.arange(ntiles, dtype=np.int64)
    skip_bm = ((skip_u8[tile_ids >> 3] >> (tile_ids & 7)) & 1) != 0

    n_node_i32 = N * n_far * 2
    node_us = arr[n_skip_i32:n_skip_i32 + n_node_i32].reshape(N, n_far, 2).astype(np.float64)
    node_gpu_ms = node_us[:, :, 0] / 1000.0
    node_rx_ms = node_us[:, :, 1] / 1000.0

    slot_u16_w = 1 + n_far
    cand_u16_all = arr[n_skip_i32 + n_node_i32:].view(np.uint16)
    cand_u16 = cand_u16_all[:k_slots * slot_u16_w].reshape(k_slots, slot_u16_w)
    pred_gpu_ms = np.zeros((ntiles, n_far), dtype=np.float64)
    rem_rx_ms = np.zeros((ntiles, n_far), dtype=np.float64)
    rem_patch_cnt = np.zeros((ntiles, n_far), dtype=np.float64)

    cand_tiles_set = np.zeros(ntiles, dtype=bool)
    cand_gpu_sum = np.zeros((N, n_far), dtype=np.float64)
    cand_rx_sum = np.zeros((N, n_far), dtype=np.float64)
    for slot in range(k_slots):
        tid_p1 = int(cand_u16[slot, 0])
        if tid_p1 <= 0 or tid_p1 > ntiles:
            continue
        tid = tid_p1 - 1
        r_own = int(own_base_np[tid])
        cand_tiles_set[tid] = True
        for s in range(n_far):
            raw_q = int(cand_u16[slot, 1 + s])
            p_cnt_q = (raw_q >> 12) & 0xF
            joint_ms = ((raw_q & 0x0FFF) * 8.0) / 1000.0
            tot_r = max(node_gpu_ms[r_own, s] + node_rx_ms[r_own, s], 1e-6)
            rx_frac = node_rx_ms[r_own, s] / tot_r
            pred_gpu_ms[tid, s] = joint_ms * (1.0 - rx_frac)
            rem_rx_ms[tid, s] = joint_ms * rx_frac
            rem_patch_cnt[tid, s] = float(p_cnt_q)
            cand_gpu_sum[r_own, s] += pred_gpu_ms[tid, s]
            cand_rx_sum[r_own, s] += rem_rx_ms[tid, s]

    for r in range(N):
        other = np.where((own_base_np == r) & (~skip_bm) & (~cand_tiles_set))[0]
        if len(other) > 0:
            for s in range(n_far):
                rem_g = max(0.0, node_gpu_ms[r, s] - cand_gpu_sum[r, s])
                rem_x = max(0.0, node_rx_ms[r, s] - cand_rx_sum[r, s])
                pred_gpu_ms[other, s] = rem_g / len(other)
                rem_rx_ms[other, s] = rem_x / len(other)
    if candidate_mask is not None:
        candidate_mask[:] = cand_tiles_set
    if n_far == 1:
        return (
            skip_bm,
            pred_gpu_ms[:, 0],
            rem_rx_ms[:, 0],
            rem_patch_cnt[:, 0],
            node_gpu_ms[:, 0] + node_rx_ms[:, 0],
        )
    return skip_bm, pred_gpu_ms, rem_rx_ms, rem_patch_cnt, node_gpu_ms + node_rx_ms


def expand_remote_splats_with_dedup(
    rem_bbox: torch.Tensor,
    rem_sh_fb: torch.Tensor,
    cur_owner: torch.Tensor,
    rank: int,
    tw: int,
    ntiles: int,
    M: int,
    patch_mask_u8: torch.Tensor | None,
    splat_id_offset: int,
    alive_mask: torch.Tensor | None = None,
):
    """Expand unpacked remote splat bounding boxes onto owned tiles and apply true 1-bit `M_patch[tau, m]` dedup."""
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
        if alive_mask is not None:
            own_ok &= alive_mask[tiles]
        tiles = tiles[own_ok]
        rep_s = rep_s[own_ok]
    else:
        return torch.empty(0, dtype=torch.long, device=dev), torch.empty(0, dtype=torch.int32, device=dev)

    # Every candidate (stage, shard, tile) is represented exclusively by
    # core patches and/or exact fallback records. Even an all-fallback group
    # must suppress a normal bbox crossing its tile. Recover the tag from the
    # exact records themselves so no side channel or Gaussian ID is needed.
    fb = rem_sh_fb < 0
    if bool(fb.any().item()):
        fb_tiles = ((b64[fb] >> 16) & 255) * tw + (b64[fb] & 255)
        fb_mask = build_bitpacked_patch_mask(fb_tiles, rem_sh_fb[fb] & 0x7fffffff, ntiles, M, dev)
        patch_mask_u8 = fb_mask if patch_mask_u8 is None else (patch_mask_u8 | fb_mask)
    if patch_mask_u8 is not None:
        sh_id = rem_sh_fb[rep_s].long() & 0x7fffffff
        masked = ((patch_mask_u8[tiles, sh_id >> 3] >> (sh_id & 7)) & 1) != 0
        keep = fb[rep_s] | ~masked
        tiles, rep_s = tiles[keep], rep_s[keep]

    toks = (rep_s + splat_id_offset).to(torch.int32)
    return tiles, toks


def start_stage0_splats(buffers, counts, owners, rank):
    """Attach predictions only for offload runs. No extra collective."""
    sent = 0
    if counts is not None:
        buffers, sent = attach_far_counts(buffers, counts, owners, rank)
    work, recv, lengths = start_all_to_all_async(buffers, len(buffers))
    return work, recv, lengths, sent


_CTRL_GROUP_CACHE: dict[int, object] = {}
_CTRL_EXECUTOR = ThreadPoolExecutor(max_workers=1)


def _get_ctrl_group():
    """Return a dedicated Gloo control group for O(log N) tree all-reduce so P2P tags never collide with data traffic."""
    world_key = id(dist.group.WORLD)
    grp = _CTRL_GROUP_CACHE.get(world_key)
    if grp is None:
        grp = dist.new_group(backend=dist.get_backend())
        _CTRL_GROUP_CACHE[world_key] = grp
    return grp


def tree_allreduce_sum(tensor: torch.Tensor, rank: int, world_size: int, group=None) -> int:
    """
    Exact O(log N)-hop tree all-reduce (SUM) over P2P sends/recvs for compact Stage-0 control buffers:
      - Power-of-2 world_size (2, 4, 8, 16, 32): exact log2(N)-hop recursive doubling (butterfly).
      - Non-power-of-2 world_size: exact ceil(log2 N)-hop binomial-tree reduce + binomial broadcast.
    Returns the exact hop count executed.
    """
    if world_size <= 1:
        return 0
    grp = _get_ctrl_group() if group is None else group
    peer_buf = torch.empty_like(tensor)
    is_pow2 = (world_size & (world_size - 1)) == 0
    if is_pow2:
        hops = int(round(math.log2(world_size)))
        for k in range(hops):
            peer = rank ^ (1 << k)
            ops = [
                dist.P2POp(dist.isend, tensor, peer, group=grp),
                dist.P2POp(dist.irecv, peer_buf, peer, group=grp),
            ]
            reqs = dist.batch_isend_irecv(ops)
            for req in reqs:
                req.wait()
            tensor.add_(peer_buf)
        return hops

    # Binomial-tree reduce to rank 0 + binomial-tree broadcast from rank 0
    hops = int(math.ceil(math.log2(world_size)))
    step = 1
    while step < world_size:
        if (rank % (2 * step)) == 0:
            src = rank + step
            if src < world_size:
                dist.recv(peer_buf, src=src, group=grp)
                tensor.add_(peer_buf)
        elif (rank % step) == 0:
            dst = rank - step
            dist.send(tensor, dst=dst, group=grp)
            break
        step <<= 1
    step = 1 << (hops - 1)
    while step >= 1:
        if (rank % (2 * step)) == 0:
            dst = rank + step
            if dst < world_size:
                dist.send(tensor, dst=dst, group=grp)
        elif (rank % step) == 0:
            src = rank - step
            dist.recv(tensor, src=src, group=grp)
        step >>= 1
    return 2 * hops


class _TreeAllReduceHandle:
    def __init__(self, future):
        self._future = future

    def wait(self):
        return self._future.result()


def tree_allreduce_sum_async(tensor: torch.Tensor, rank: int, world_size: int, group=None):
    """Launch non-blocking O(log N)-hop tree all-reduce on a dedicated control group."""
    grp = _get_ctrl_group() if group is None else group
    fut = _CTRL_EXECUTOR.submit(tree_allreduce_sum, tensor, rank, world_size, grp)
    return _TreeAllReduceHandle(fut)


def launch_route(rank, N, owners, tmax, cyc, tokens, far_work, raster_ms, bw_gbps,
                 fraction, beta, gamma, patch_first=True, n_far=1):
    """All ranks send disjoint home-tile slots via exact O(log N)-hop tree all-reduce."""
    n = len(owners)
    if far_work is None:
        shape = (n, n_far) if n_far > 1 else (n,)
        far_work = (np.zeros(shape),) * 3
    splats, patches, rx_splats = far_work
    packet = pack_stage0_sync_compact(
        rank, N, n, owners, tmax.cpu().numpy().astype(np.float64),
        cyc.cpu().numpy().astype(np.float64), tokens.cpu().numpy().astype(np.float64),
        splats, patches, t_rast_w0_ms=max(0.05, raster_ms), eff_bw_gbps=bw_gbps * 0.865,
        offload_frac=fraction, beta=beta, gamma=gamma, rx_splats=rx_splats, patch_first=patch_first,
    )
    work = tree_allreduce_sum_async(packet, rank, N)
    return work, packet


def resolve_route(packet, owners, N, fraction, patch_first, gamma, bw_gbps, n_far=1, ext=None):
    ret_ms = 2052 * 8 / (bw_gbps * 0.865e6)
    if ext is not None and hasattr(ext, "resolve_route_compact_cpp"):
        own_t = torch.as_tensor(owners, dtype=torch.int32).contiguous()
        skip_t, far_t, n_mig, n_adv = ext.resolve_route_compact_cpp(
            packet.contiguous(), own_t, int(N), int(len(owners)), int(n_far),
            float(fraction), bool(patch_first), float(ret_ms), 0.11,
        )
        skip = skip_t.numpy()
        far = far_t.numpy()
        moved = far != owners
        return skip, far, moved, int(n_mig), int(n_adv)

    advertised = np.zeros(len(owners), dtype=bool)
    skip, gpu, rx, patches, _ = unpack_stage0_sync_compact(
        packet, N, len(owners), owners, fraction, n_far=n_far, candidate_mask=advertised,
    )
    if n_far > 1:
        stage_costs = [gpu[:, s] + rx[:, s] for s in range(n_far)]
        stage_patches = [patches[:, s] for s in range(n_far)]
        stage_rx = [rx[:, s] for s in range(n_far)]
        far, moved, n, _ = schedule_far_offload(
            owners, np.zeros(len(owners)), gpu.sum(axis=1) * 1e6, patches.sum(axis=1),
            stage_costs_list=stage_costs, stage_patch_list=stage_patches, stage_rx_list=stage_rx,
            num_nodes=N, offload_frac=fraction, patch_first=patch_first,
            gamma=gamma, candidate_mask=advertised, return_patch_ms=ret_ms,
        )
    else:
        far, moved, n, _ = schedule_far_offload(
            owners, np.zeros(len(owners)), gpu * 1e6, patches, rem_rx_ms=rx,
            pred_rem_gpu_ms=gpu, num_nodes=N, offload_frac=fraction, patch_first=patch_first,
            gamma=gamma, candidate_mask=advertised, return_patch_ms=ret_ms,
        )
    return skip, far, moved, n, int(advertised.sum())


def tile_pixels(ids, tw, device):
    # cam_to_viewmat_K aligns both dimensions to 16.
    t = torch.as_tensor(ids, device=device, dtype=torch.long)[:, None]
    p = torch.arange(256, device=device)
    return (t // tw) * 16 + p // 16, (t % tw) * 16 + p % 16


def reset_helpers(state, tw, owners, far, rank, stream):
    ids = np.flatnonzero((far == rank) & (owners != rank))
    if ids.size:
        with stream_context(stream):
            y, x = tile_pixels(ids, tw, state.device)
            state[y, x, :3] = 0
            state[y, x, 3] = 1


def return_far_tiles(ext, state, rgb, tw, owners, far, rank, N, dtype, stream):
    """One return per migrated tile. Verify source, destination, ordering and precision."""
    h, w = state.shape[:2]
    data_bytes = 1024 * dtype.itemsize
    moved = owners != far
    send = []
    payload = 0
    with stream_context(stream):
        for dst in range(N):
            ids = np.flatnonzero(moved & (far == rank) & (owners == dst)).astype(np.int32)
            if not ids.size:
                send.append(torch.empty(0, dtype=torch.uint8))
                continue
            y, x = tile_pixels(ids, tw, state.device)
            rgba = state[y, x].to(dtype).contiguous().cpu().view(torch.uint8).flatten()
            header = torch.from_numpy(np.r_[np.int32(ids.size), ids].astype(np.int32)).view(torch.uint8)
            send.append(torch.cat((header, rgba)))
            payload += rgba.numel()
    work, recv, lengths = start_all_to_all_async(send, N)
    work.wait()
    ids_all, data_all = [], []
    for src, chunk in enumerate(recv.split(lengths)):
        expected = np.flatnonzero(moved & (owners == rank) & (far == src))
        count = expected.size
        if not count and not chunk.numel():
            continue
        header_bytes = 4 + count * RET_PATCH_HDR_BYTES
        if not count or chunk.numel() != header_bytes + count * data_bytes:
            raise RuntimeError("Missing or unexpected far-tile payload")
        header = chunk[:header_bytes].view(torch.int32)
        if int(header[0]) != count or not np.array_equal(header[1:].numpy(), expected):
            raise RuntimeError("Invalid far-tile return IDs")
        ids_all.append(header[1:])
        data_all.append(chunk[header_bytes:].view(dtype).reshape(count, 256, 4))
    if ids_all:
        with stream_context(stream):
            ext.launch_associative_merge(h, w, tw, torch.cat(ids_all).to(state.device),
                                         torch.cat(data_all).to(state.device), state, rgb)
    return sum(x.numel() for x in send), payload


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
    partition_policy: str = "hybrid2d",
    prev_tile_cyc: np.ndarray | None = None,
    patch_dtype: torch.dtype = torch.float16,
    retina_aabbs: torch.Tensor | None = None,
    retina_g_off: torch.Tensor | None = None,
    retina_g_sh: torch.Tensor | None = None,
    gt_img: torch.Tensor | None = None,
    ref_img: torch.Tensor | None = None,
    lpips_eval: LPIPSEvaluator | None = None,
    bw_gbps: float = 10.0,
    audit_overselection: bool = False,
    capture_route: dict | None = None,
    replay_route: dict | None = None,
    strict_all_shards: bool = False,
):
    """
    Execute real N-node asynchronous distributed rendering with dual CUDA streams, pinned host buffers,
    non-blocking All-to-All overlap, hidden Stage-0 route sync, and 1-hop 2 KB associative merge.
    """
    dev = local_means.device
    stream_comm = torch.cuda.Stream(device=dev)
    stream_pb = torch.cuda.Stream(device=dev)
    stream_rast = torch.cuda.Stream(device=dev)

    enable_offload = enable_offload and W_stages > 1 and offload_frac > 0
    fraction = offload_frac if enable_offload else 0.0
    trial_audit = []
    times_ms = []
    fe_ms_list, pb_ms_list, comm_ms_list, pb_comm_ms_list, rast_ms_list, sync_wait_ms_list, merge_ms_list = [], [], [], [], [], [], []
    bytes_mb_last = 0.0
    payload_mb_last = 0.0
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

        # Compute local Sec. 5.1 hybrid compressed workload w_hyb(tau) = n_s(tau) + gamma * n_p(tau)
        if partition_policy == "hybrid2d" and fid.numel() > 0:
            n_star = 2048.0 / 48.0
            pt_k = g_sh * ntiles + itiles.long()
            u_pt, inv_pt_w = torch.unique(pt_k, return_inverse=True)
            pt_c = torch.bincount(inv_pt_w, minlength=u_pt.numel()).float()
            pt_t = u_pt % ntiles
            pt_w = torch.where(pt_c > n_star, torch.full_like(pt_c, float(gamma)), pt_c)
            hyb_loc = torch.zeros(ntiles, dtype=torch.float32, device=dev)
            hyb_loc.scatter_add_(0, pt_t, pt_w)
            base_w_loc = hyb_loc.cpu()
        else:
            base_w_loc = pv["tcounts"].float().cpu()

        agg_vec = torch.cat([base_w_loc, z_hist_loc], dim=0)
        dist.all_reduce(agg_vec, op=dist.ReduceOp.SUM)
        # Ring estimate per rank for the base partition and depth histogram
        agg_wire_b = int(round(2.0 * (N - 1) / max(1, N) * agg_vec.numel() * 4))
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
        # Count serialized records and split sizes. All-reduce traffic uses a ring estimate.
        total_tx_bytes = agg_wire_b
        payload_tx_bytes = 0
        far_start_stage = 2 if W_stages >= 3 else 1
        alive_mask_gpu = torch.ones(ntiles, dtype=torch.bool, device=dev)
        own_far_np = own_base_np.copy()
        moved_mask = np.zeros(ntiles, dtype=bool)
        n_migrated = 0
        dead_pct = 0.0
        tile_cyc_accum = torch.zeros(ntiles, dtype=torch.float32, device=dev)
        far_cyc_accum = torch.zeros(ntiles, dtype=torch.float32, device=dev)
        pred_cyc_w0_loc = np.zeros(ntiles, dtype=np.float64)

        # Pending async Stage-0 compact 3.2 KB route-sync handle (hidden behind Stage 1!)
        sync_work = None
        sync_buf_cpu = None
        sync_payload_bytes_last = 0
        sync_wait_ms_acc = 0.0
        return_merge_ms = 0.0
        t_rast_w0_ms = 0.5
        fb_isect_acc = 0
        cand_isect_acc = 0
        ov_grp_acc = 0
        tot_rem_grp_acc = 0
        ov_excess_b_acc = 0.0
        theo_min_mb_acc = 0.0
        pred_r2_last = 0.0

        forecast_bytes = interval_bytes = return_bytes = 0
        interval_waits = []
        n_advertised = n_predicted = n_actual_moved_patches = 0
        skip_bm = np.zeros(ntiles, dtype=bool)
        far_work = None
        t_pb_comm_acc = 0.0
        t_rast_acc = 0.0
        pb_events: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
        rast_events: list[tuple[int, torch.cuda.Event, torch.cuda.Event]] = []
        stage_timeline: list[dict] = []

        for w in range(W_stages):
            t_stage_start = time.perf_counter()
            sync_stage_ms = 0.0
            iv_stage_ms = 0.0
            pack_s_ms = 0.0
            s_wait_ms = 0.0
            p_wait_ms = 0.0
            # Complete hidden compact Stage-0 sync just before entering Far Stage (w == far_start_stage)
            if w == far_start_stage and (sync_work is not None or replay_route is not None):
                t_sw0 = time.perf_counter()
                if replay_route is None:
                    sync_work.wait()
                    skip_bm, own_far_np, moved_mask, n_migrated, n_advertised = resolve_route(
                        sync_buf_cpu, own_base_np, N, fraction, patch_first, gamma, bw_gbps,
                        n_far=max(1, W_stages - far_start_stage), ext=ext,
                    )
                    sync_work = None
                else:
                    if not np.array_equal(own_base_np, replay_route["base"]):
                        raise ValueError("Precision replay requires identical home tiles")
                    skip_bm, own_far_np = replay_route["skip"], replay_route["far"]
                    moved_mask = own_far_np != own_base_np
                    n_migrated = int(moved_mask.sum())
                if enable_skip:
                    dead_pct = float(skip_bm.mean() * 100.0)
                    alive_mask_gpu = torch.from_numpy(~skip_bm).to(dev)
                if n_migrated:
                    tile_owner_cur = torch.from_numpy(own_far_np).to(dev).long()
                    reset_helpers(state_rgba, tw, own_base_np, own_far_np, rank, stream_rast)
                sync_stage_ms = (time.perf_counter() - t_sw0) * 1000.0
                sync_wait_ms_acc += sync_stage_ms

            t_s0 = time.perf_counter()
            mw = (isect_stage == w) & alive_mask_gpu[itiles]
            fid_w = fid[mw]
            it_w = itiles[mw]
            gsh_w = g_sh[mw]

            # Keep the base representation when rerouting. A source that becomes
            # the helper can consume its own patch. Home splats now travel to it.
            # Owner-routed 1-copy cross-rank [z_L, z_U] interval sync (zero N-1 broadcast replication!)
            precomp_bounds = None
            if mode in ("amortized", "raw_count"):
                l_gt, l_gsh, l_zL, l_zU = extract_candidate_depth_intervals(
                    fid_w, it_w, gsh_w, shard_to_node, tile_owner_base, pv["dep"],
                    ntiles=ntiles, num_nodes=N, mode=mode,
                    m2d=pv["m2d"], radii=pv["radii"], tw=tw, th=th_n,
                    strict_all_shards=strict_all_shards,
                )
                iv_start = time.perf_counter()
                precomp_bounds, iv_wire_b = sync_candidate_intervals_owner_routed(
                    l_gt, l_gsh, l_zL, l_zU, tile_owner_cur, bsp_rank, ntiles, rank, N, dev,
                )
                iv_stage_ms = (time.perf_counter() - iv_start) * 1000.0
                interval_waits.append(iv_stage_ms)
                interval_bytes += iv_wire_b
                total_tx_bytes += iv_wire_b

            sel = select_hybrid_representation(
                fid_w, it_w, gsh_w, shard_to_node, tile_owner_base,
                ntiles=ntiles, num_nodes=N, mode=mode,
                use_interval_split=(mode in ("amortized", "raw_count")),
                patch_include_local=(rc_dict is not None),
                depths=pv["dep"], bsp_rank=bsp_rank,
                m2d=pv["m2d"], radii=pv["radii"], tw=tw, th=th_n,
                precomputed_excl_bounds=precomp_bounds,
                audit_overselection=(audit_overselection and t_idx == trials),
                audit_tile_owner=tile_owner_cur,
                strict_all_shards=strict_all_shards,
            )
            if t_idx == trials:
                fb_isect_acc += int(sel["fallback_isect_count"])
                cand_isect_acc += int(sel["patch_cand_isect_count"])
                ov_grp_acc += int(sel["overselect_groups"])
                tot_rem_grp_acc += int(sel["total_remote_groups"])
                ov_excess_b_acc += float(sel["overselect_excess_bytes"])
                theo_min_mb_acc += float(sel["theoretical_min_mb"])
            icp = sel["isect_in_core_patch"]
            is_fb = sel["isect_is_fallback"]
            core_idx = torch.where(icp)[0]

            # (1) Launch non-blocking Stage-w splat stream S_w on `stream_comm` FIRST so Ethernet
            #     transfer overlaps with GPU pre-blending of P_w on `stream_pb`!
            #     Pure patch_only baselines (RetinaGS) skip splat packing and collective entirely.
            counts = None
            if mode != "patch_only":
                s_send_bufs, s_wire_b = pack_splat_stream_pinned(
                    N, rank, tw, fid_w, it_w, gsh_w, icp, tile_owner_cur[it_w] != rank, is_fb,
                    tile_owner_cur, pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"],
                    stream_comm,
                )
                total_tx_bytes += s_wire_b
                payload_tx_bytes += s_wire_b
                if w == 0 and W_stages > 1 and enable_offload and replay_route is None:
                    counts = predict_far_counts(fid, itiles, g_sh, isect_stage, shard_to_node,
                                                tile_owner_base, pv, N, far_start_stage, W_stages, mode,
                                                per_stage=(W_stages - far_start_stage > 1))
                s_work, s_recv_flat, s_lens, f_bytes = start_stage0_splats(s_send_bufs, counts, own_base_np, rank)
                forecast_bytes += f_bytes
                total_tx_bytes += f_bytes
            else:
                s_work, s_recv_flat, s_lens = None, torch.empty(0, dtype=torch.uint8), [0] * N

            # (2) Concurrently pre-blend Stage-w dense cores P_w on `stream_pb`
            stream_pb.wait_stream(torch.cuda.current_stream(dev))
            with stream_context(stream_pb):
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
                    ev_ps = torch.cuda.Event(enable_timing=True)
                    ev_pe = torch.cuda.Event(enable_timing=True)
                    ev_ps.record(stream_pb)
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
                    ev_pe.record(stream_pb)
                    pb_events.append((w, ev_ps, ev_pe))
                else:
                    p_tids = torch.empty(0, dtype=torch.int32, device=dev)
                    p_deps = torch.empty(0, dtype=torch.float32, device=dev)
                    p_shs = torch.empty(0, dtype=torch.int32, device=dev)
                    p_rgba = torch.empty((0, 256, 4), dtype=patch_dtype, device=dev)
                    p_tx_mask = torch.empty(0, dtype=torch.bool, device=dev)

            # (3) Launch non-blocking Stage-w patch stream P_w while awaiting S_w.
            #     Pure splat_only baselines (Grendel-GS, Count-2D, LPT) skip patch packing & collective entirely.
            if mode != "splat_only":
                p_send_bufs, p_wire_b = pack_patch_stream_pinned(
                    N, rank, tile_owner_cur, p_tids, p_deps, p_shs, p_rgba, p_tx_mask, stream_pb,
                )
                total_tx_bytes += p_wire_b
                # Application payload bytes exclude the 12 B per-patch header
                p_elem_b = 4 if patch_dtype == torch.float32 else 2
                p_rec_b = PATCH_HDR_BYTES + 256 * 4 * p_elem_b
                payload_tx_bytes += (p_wire_b // p_rec_b) * (256 * 4 * p_elem_b) if p_wire_b > 0 else 0
                p_work, p_recv_flat, _ = start_all_to_all_async(p_send_bufs, N)
            else:
                p_work, p_recv_flat = None, torch.empty(0, dtype=torch.uint8)

            # Wait for active S_w and P_w transfers and unpack onto GPU on `stream_rast`
            if s_work is not None:
                t_ws0 = time.perf_counter()
                s_work.wait()
                s_wait_ms = (time.perf_counter() - t_ws0) * 1000.0
            if p_work is not None:
                t_wp0 = time.perf_counter()
                p_work.wait()
                p_wait_ms = (time.perf_counter() - t_wp0) * 1000.0
            if counts is not None:
                s_recv_flat, far_work = split_far_counts(s_recv_flat, s_lens, counts, own_base_np, rank)
                n_predicted = int(far_work[1].sum())
            t_s1 = time.perf_counter()
            t_pb_comm_acc += (t_s1 - t_s0) * 1000.0

            stream_rast.wait_stream(stream_pb)
            stream_rast.wait_stream(torch.cuda.current_stream(dev))
            ev_rs = torch.cuda.Event(enable_timing=True)
            ev_re = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream_rast):
                ev_rs.record(stream_rast)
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

                # Receiver-side true 1-bit bit-packed deduplication mask M_patch[tau, m] (`ceil(M/8)` B/tile)
                patch_mask = None
                if all_ptids.numel() > 0 and mode in ("amortized", "raw_count"):
                    patch_mask = build_bitpacked_patch_mask(all_ptids, all_pshs, ntiles, M, dev)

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
                    rem_bbox, rem_sh_fb, tile_owner_cur, rank, tw, ntiles, M, patch_mask, n_loc_g, alive_mask_gpu,
                )
                s_tiles = torch.cat([loc_s_tiles, rem_s_tiles], dim=0)
                s_toks = torch.cat([loc_s_toks, rem_s_toks], dim=0)
                s_deps = u_dep[s_toks.long()] if s_toks.numel() > 0 else torch.empty(0, dtype=torch.float32, device=dev)

                if n_migrated and all_ptids.numel():
                    n_actual_moved_patches += int((tile_owner_base[all_ptids.long()] != rank).sum().item())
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
                own_cur_mask = (tile_owner_cur == rank)
                own_mask_u8 = own_cur_mask.to(torch.uint8).contiguous()
                ext.launch_unified_hybrid_compositor(
                    H, W, th_n, tw, 1 if w == 0 else 0,
                    toff, st_toks, u_m2d, u_con, u_col, u_opac,
                    all_prgba, state_rgba, out_rgb, t_tmax, t_cyc, own_mask_u8,
                )
                ev_re.record(stream_rast)
                rast_events.append((w, ev_rs, ev_re))
                tile_cyc_accum += torch.where(own_cur_mask, t_cyc.float(), torch.zeros_like(tile_cyc_accum))
                if w >= far_start_stage:
                    far_cyc_accum += torch.where(own_cur_mask, t_cyc.float(), torch.zeros_like(far_cyc_accum))

            if not async_pipeline or w == 0 or w == W_stages - 1:
                stream_rast.synchronize()
            t_s2 = time.perf_counter()
            t_rast_stage_ms = (t_s2 - t_s1) * 1000.0
            t_rast_acc += t_rast_stage_ms
            if w == 0:
                t_rast_w0_ms = max(0.05, t_rast_stage_ms)
            stage_timeline.append({
                "w": w,
                "sync_wait_ms": sync_stage_ms,
                "interval_wait_ms": iv_stage_ms,
                "s_wait_ms": s_wait_ms,
                "p_wait_ms": p_wait_ms,
                "stage_wall_ms": (t_s2 - t_stage_start) * 1000.0,
            })

            # Launch NON-BLOCKING compact 3.2 KB single-round Stage-0 route sync hidden behind Stage 1 (w == 1)!
            if w == 0 and W_stages > 1 and (enable_skip or enable_offload) and replay_route is None:
                if t_idx == trials and far_work is not None:
                    fw_s = far_work[0].sum(axis=1) if far_work[0].ndim == 2 else far_work[0]
                    fw_p = far_work[1].sum(axis=1) if far_work[1].ndim == 2 else far_work[1]
                    p_cyc_loc, _ = predict_remaining_load(
                        t_tmax.cpu().numpy().astype(np.float64),
                        fw_s, fw_p,
                        t_cyc.cpu().numpy().astype(np.float64),
                        tcnt.cpu().numpy().astype(np.float64),
                        beta=beta, gamma=gamma, eps=1e-4,
                    )
                    my_t = (own_base_np == rank)
                    pred_cyc_w0_loc[my_t] = p_cyc_loc[my_t]
                sync_work, sync_buf_cpu = launch_route(
                    rank, N, own_base_np, t_tmax, t_cyc, tcnt, far_work,
                    t_rast_w0_ms, bw_gbps, fraction, beta, gamma, patch_first,
                    n_far=max(1, W_stages - far_start_stage),
                )
                sync_payload_bytes_last = sync_buf_cpu.numel() * 4
                total_tx_bytes += int(round(2.0 * (N - 1) / N * sync_payload_bytes_last))

        if n_migrated:
            t_rm0 = time.perf_counter()
            return_bytes, ret_payload = return_far_tiles(
                ext, state_rgba, out_rgb, tw, own_base_np, own_far_np, rank, N, patch_dtype, stream_rast,
            )
            stream_rast.synchronize()
            return_merge_ms = (time.perf_counter() - t_rm0) * 1000.0
            total_tx_bytes += return_bytes
            payload_tx_bytes += ret_payload

        torch.cuda.synchronize()
        t_frame1 = time.perf_counter()
        # Measure local framebuffer completion with exact non-negative phase decomposition.
        if t_idx >= 1:
            local_ms = (t_frame1 - t_frame0) * 1000.0
            local_fe = (t_after_fe - t_frame0) * 1000.0
            local_ctrl = max(0.0, sync_wait_ms_acc + return_merge_ms)
            rem_ms = max(0.0, local_ms - local_fe - local_ctrl)
            total_be_all = sum(float(es.elapsed_time(ee)) for _, es, ee in rast_events)
            total_pb_all = sum(float(es.elapsed_time(ee)) for _, es, ee in pb_events)
            # Uniform directly-measured critical-path attribution across all baselines (no assumed stage hiding)
            measured_comm_ms = sum(
                st["interval_wait_ms"] + st["s_wait_ms"] + st["p_wait_ms"]
                for st in stage_timeline
            )
            local_comm = min(rem_ms, max(0.0, measured_comm_ms))
            exposed_gpu_ms = max(0.0, rem_ms - local_comm)
            gpu_sum = total_pb_all + total_be_all
            if gpu_sum > 1e-9:
                local_be = exposed_gpu_ms * (total_be_all / gpu_sum)
                local_pb = exposed_gpu_ms * (total_pb_all / gpu_sum)
                overlap_ratio = max(0.0, 1.0 - exposed_gpu_ms / gpu_sum)
            else:
                local_be, local_pb, overlap_ratio = 0.0, 0.0, 0.0
            timing = torch.tensor([local_ms, local_fe, local_pb, local_comm, local_be, local_ctrl,
                                   sync_wait_ms_acc, total_be_all, total_pb_all, *interval_waits], dtype=torch.float64)
            all_timings = [torch.empty_like(timing) for _ in range(N)]
            dist.all_gather(all_timings, timing)
            rank_ms = [float(t[0]) for t in all_timings]
            slowest = int(np.argmax(rank_ms))
            critical = all_timings[slowest].tolist()
            mean_be = float(np.mean([float(t[4]) for t in all_timings]))
            be_skew = max(0.0, critical[4] - mean_be)
            be_mean_seg = max(0.0, critical[4] - be_skew)
            sync_wait_seg = critical[5] + be_skew
            times_ms.append(critical[0])
            fe_ms_list.append(critical[1])
            pb_ms_list.append(critical[2])
            comm_ms_list.append(critical[3])
            pb_comm_ms_list.append(critical[2] + critical[3])
            rast_ms_list.append(be_mean_seg)
            sync_wait_ms_list.append(sync_wait_seg)
            merge_ms_list.append(critical[5])

            # Each active variable-sized exchange sends one int64 length per peer:
            # hybrid modes run 2 interval + 2 data exchanges/stage; pure splat_only/patch_only run 1 data exchange/stage.
            n_stage_xchg = 4 if mode in ("amortized", "raw_count") else 1
            size_bytes = 8 * (N - 1) * (W_stages * n_stage_xchg + int(n_migrated > 0))
            total_tx_bytes += size_bytes
            traffic = torch.tensor([total_tx_bytes, payload_tx_bytes, forecast_bytes, interval_bytes,
                                    return_bytes, n_predicted, n_actual_moved_patches], dtype=torch.int64)
            dist.all_reduce(traffic, op=dist.ReduceOp.SUM)
            tx, payload, forecasts, intervals, returned, predicted, actual = traffic.tolist()
            bytes_mb_last = tx / 1e6
            payload_mb_last = payload / 1e6
            n_migrated_last = int(n_migrated)
            dead_pct_last = float(dead_pct)
            # Populate exact per-stage CUDA GPU durations into stage_timeline (directly measured, zero assumption)
            pb_by_w = {sw: float(es.elapsed_time(ee)) for sw, es, ee in pb_events}
            rast_by_w = {sw: float(es.elapsed_time(ee)) for sw, es, ee in rast_events}
            for st_rec in stage_timeline:
                sw = st_rec["w"]
                st_rec["pb_gpu_ms"] = pb_by_w.get(sw, 0.0)
                st_rec["rast_gpu_ms"] = rast_by_w.get(sw, 0.0)
            trial_audit.append(dict(
                rank_ms=rank_ms, slowest_rank=slowest, frame_ms=critical[0],
                route_apply_ms=critical[6], total_be_ms=critical[7], total_pb_ms=critical[8],
                measured_comm_ms=measured_comm_ms, overlap_ratio=overlap_ratio,
                interval_exchange_ms=critical[9:], stage_timeline=stage_timeline,
                predicted_patch_groups=predicted, candidate_tiles=n_advertised,
                n_migrated=n_migrated, migrated_core_patches=actual,
                forecast_bytes=forecasts, interval_bytes=intervals, return_bytes=returned,
                return_payload_bytes=n_migrated * 1024 * patch_dtype.itemsize,
                total_bytes=tx, payload_bytes=payload, split_size_bytes=size_bytes * N,
            ))

        if t_idx == trials:
            if capture_route is not None:
                capture_route.update(base=own_base_np.copy(), skip=skip_bm.copy(), far=own_far_np.copy())
            stats = torch.tensor([fb_isect_acc, cand_isect_acc, ov_grp_acc, tot_rem_grp_acc,
                                  ov_excess_b_acc, theo_min_mb_acc], dtype=torch.float64)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            fb_isect_acc, cand_isect_acc, ov_grp_acc, tot_rem_grp_acc, ov_excess_b_acc, theo_min_mb_acc = stats.tolist()
            # Stage-0 remaining-load prediction R^2 audit across alive tiles
            if W_stages > 1 and enable_offload and replay_route is None:
                p_all = torch.from_numpy(pred_cyc_w0_loc).to(torch.float64)
                f_all = far_cyc_accum.cpu().to(torch.float64)
                dist.all_reduce(p_all, op=dist.ReduceOp.SUM)
                dist.all_reduce(f_all, op=dist.ReduceOp.SUM)
                p_np = p_all.numpy()
                f_np = f_all.numpy()
                valid_r2 = (~skip_bm) & (f_np > 0.0) & (p_np > 0.0)
                if int(valid_r2.sum()) >= 3:
                    cc = float(np.corrcoef(p_np[valid_r2], f_np[valid_r2])[0, 1])
                    pred_r2_last = round(cc * cc, 4) if math.isfinite(cc) else 0.0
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
        "trial_audit": trial_audit,
        "timing": "rank maximum through framebuffer completion",
        "route_replay": replay_route is not None,
        "route_tiles": [[int(t), int(own_base_np[t]), int(own_far_np[t])]
                        for t in np.flatnonzero(own_base_np != own_far_np)],
        "overselection_audited": audit_overselection,
        "partition_policy": partition_policy,
        "patch_dtype": str(patch_dtype),
        "mode": mode,
        "patch_first": patch_first,
        "enable_skip": enable_skip,
        "enable_offload": enable_offload,
        "std_ms": std_t,
        "max_dev_pct": max_dev_pct,
        "trial_ms": times_ms,
        "p95_ms": float(np.percentile(times_ms, 95)),
        "fe_ms": float(np.median(fe_ms_list)),
        "pb_ms": float(np.median(pb_ms_list)),
        "comm_ms": float(np.median(comm_ms_list)),
        "pb_comm_ms": float(np.median(pb_comm_ms_list)),
        "be_ms": float(np.median(rast_ms_list)),
        "sync_wait_ms": float(np.median(sync_wait_ms_list)),
        "merge_ms": float(np.median(merge_ms_list)),
        "sync_payload_bytes": int(sync_payload_bytes_last),
        "total_bytes_mb": bytes_mb_last,
        "payload_bytes_mb": payload_mb_last,
        "n_migrated": n_migrated_last,
        "w0_dead_tile_pct": dead_pct_last,
        "stage_work_fracs": stage_work_fracs,
        "fallback_isect_count": int(fb_isect_acc),
        "patch_cand_isect_count": int(cand_isect_acc),
        "overselect_groups": int(ov_grp_acc),
        "total_remote_groups": int(tot_rem_grp_acc),
        "overselect_excess_bytes": float(ov_excess_b_acc),
        "theoretical_min_mb": round(float(theo_min_mb_acc), 4),
        "pred_r2": float(pred_r2_last),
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


def render_single_gpu_ref(means, quats, scales, opacities, sh, sh_deg, cam, target_w, trials: int = 5):
    """Single-Orin official gsplat 1.5.3 reference using identical 1-warmup + `trials` steady-state protocol."""
    import gsplat
    vm, Kmat, W, H = cam_to_viewmat_K(cam, target_w=target_w)
    tw, th_n = (W + 15) // 16, (H + 15) // 16
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    cam_pos = torch.from_numpy(np.array(cam["position"], dtype=np.float32)).cuda()
    times = []
    ref_rgb = None
    for t_idx in range(trials + 1):
        torch.cuda.synchronize()
        e0.record()
        radii, means2d, depths, conics, _ = gsplat.fully_fused_projection(
            means, None, quats, scales, vm[None], Kmat[None], W, H, packed=False
        )
        r0 = radii[0]
        vmask = (r0[:, 0] > 0) & (r0[:, 1] > 0) if r0.ndim == 2 else (r0 > 0)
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
        if t_idx >= 1:
            times.append(float(e0.elapsed_time(e1)))
    return ref_rgb[0].clamp(0.0, 1.0), W, H, float(np.median(times))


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
    partition_policy: str = "hybrid2d",
    bw_gbps: float = 10.0,
    retina_aabbs: torch.Tensor | None = None,
    retina_g_off: torch.Tensor | None = None,
    retina_g_sh: torch.Tensor | None = None,
) -> dict:
    """
    Execute full W-stage pipelined K-view concurrent multi-view batch serving across all N ranks
    (default K = 16 concurrent camera requests per batch).

    Runs the complete FlowGS W-stage pipeline (histogram depth quantiles, hybrid2d base partition,
    cross-rank [z_L, z_U] interval fallback, 1-bit bit-packed dedup, compact 3.2 KB Stage-0 hidden
    sync, joint receive-and-compute slack Patch-First offloading, helper return, and CUDA associative
    merge — plus true historical `prev_tile_cyc` updates for Grendel-GS Hist-2D) while pipelining
    request (k+1)'s GPU frontend projection & Stage-0 launch on `stream_fe` concurrently with
    request k's remaining stages & GPU backend compositing on `stream_be` with zero inter-request
    `dist.barrier()`.
    """
    n_cams = len(cams)
    if n_cams == 0 or concurrent_k <= 1:
        return {}
    dev = local_means.device
    stream_fe = torch.cuda.Stream(device=dev)
    stream_be = torch.cuda.Stream(device=dev)
    enable_offload = enable_offload and W_stages > 1 and offload_frac > 0
    fraction = offload_frac if enable_offload else 0.0
    prev_hist_cyc_ref = [None]  # mutable single-slot container for true Grendel-GS Hist-2D updates

    def _launch_stage(req: dict, w: int, stream_tx: torch.cuda.Stream) -> dict:
        H, W, tw, th_n, ntiles = req["H"], req["W"], req["tw"], req["th_n"], req["ntiles"]
        pv = req["pv"]
        tile_owner_cur = req["tile_owner_cur"]
        tile_owner_base = req["tile_owner_base"]
        rc_dict = req["rc_dict"]

        # GPU-side event dependency so `stream_tx` never reads default-stream H2D copies early
        stream_tx.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream_tx):
            mw = (req["isect_stage"] == w) & req["alive_mask"][req["itiles"]]
            fid_w = req["fid"][mw]
            it_w = req["itiles"][mw]
            gsh_w = req["g_sh"][mw]

            if mode in ("amortized", "raw_count"):
                l_gt, l_gsh, l_zL, l_zU = extract_candidate_depth_intervals(
                    fid_w, it_w, gsh_w, shard_to_node, tile_owner_base, pv["dep"],
                    ntiles=ntiles, num_nodes=N, mode=mode,
                    m2d=pv["m2d"], radii=pv["radii"], tw=tw, th=th_n,
                )
        precomp_bounds = None
        if mode in ("amortized", "raw_count"):
            stream_tx.synchronize()
            precomp_bounds, _ = sync_candidate_intervals_owner_routed(
                l_gt, l_gsh, l_zL, l_zU, tile_owner_cur, req["bsp_rank"], ntiles, rank, N, dev,
            )
            stream_tx.wait_stream(torch.cuda.current_stream(dev))

        with torch.cuda.stream(stream_tx):
            sel = select_hybrid_representation(
                fid_w, it_w, gsh_w, shard_to_node, tile_owner_base,
                ntiles=ntiles, num_nodes=N, mode=mode,
                use_interval_split=(mode in ("amortized", "raw_count")),
                patch_include_local=(rc_dict is not None),
                depths=pv["dep"], bsp_rank=req["bsp_rank"],
                m2d=pv["m2d"], radii=pv["radii"], tw=tw, th=th_n,
                precomputed_excl_bounds=precomp_bounds,
            )
            icp = sel["isect_in_core_patch"]
            is_fb = sel["isect_is_fallback"]
            core_idx = torch.where(icp)[0]
            remote = tile_owner_cur[it_w] != rank

        counts = None
        if mode != "patch_only":
            s_send_bufs, _ = pack_splat_stream_pinned(
                N, rank, tw, fid_w, it_w, gsh_w, icp, remote, is_fb,
                tile_owner_cur, pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"],
                stream_tx,
            )
            if w == 0 and W_stages > 1 and enable_offload:
                with torch.cuda.stream(stream_tx):
                    counts = predict_far_counts(
                        req["fid"], req["itiles"], req["g_sh"], req["isect_stage"], shard_to_node,
                        req["tile_owner_base"], pv, N, 2 if W_stages >= 3 else 1, W_stages, mode,
                        per_stage=(W_stages >= 4),
                    )
            s_work, s_recv_flat, s_lens, _ = start_stage0_splats(s_send_bufs, counts, req["own_base_np"], rank)
        else:
            s_work, s_recv_flat, s_lens = None, torch.empty(0, dtype=torch.uint8), [0] * N

        with torch.cuda.stream(stream_tx):
            if core_idx.numel() > 0:
                uniq_g, cpid = torch.unique(sel["patch_group_ids"][core_idx], return_inverse=True)
                n_p = int(uniq_g.numel())
                sp = torch.argsort(cpid, stable=True)
                sc_idx = core_idx[sp]
                p_sids = fid_w[sc_idx].to(torch.int32).contiguous()
                p_cnts = torch.bincount(cpid, minlength=n_p)
                p_offs = torch.zeros(n_p + 1, dtype=torch.int32, device=dev)
                p_offs[1:] = torch.cumsum(p_cnts, dim=0).to(torch.int32)
                first_orig = sc_idx[p_offs[:-1].long()]
                p_tids = it_w[first_orig].to(torch.int32).contiguous()
                p_shs = gsh_w[first_orig].to(torch.int32).contiguous()
                p_deps = (
                    req["bsp_rank"][p_shs.long()].to(torch.float32)
                    if mode == "patch_only"
                    else pv["dep"][fid_w[first_orig].long()].contiguous()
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
                p_shs = torch.empty(0, dtype=torch.int32, device=dev)
                p_deps = torch.empty(0, dtype=torch.float32, device=dev)
                p_rgba = torch.empty((0, 256, 4), dtype=torch.float16, device=dev)
                p_tx_mask = torch.empty(0, dtype=torch.bool, device=dev)

        if mode != "splat_only":
            p_send_bufs, _ = pack_patch_stream_pinned(
                N, rank, tile_owner_cur, p_tids, p_deps, p_shs, p_rgba, p_tx_mask, stream_tx,
            )
            p_work, p_recv_flat, _ = start_all_to_all_async(p_send_bufs, N)
        else:
            p_work, p_recv_flat = None, torch.empty(0, dtype=torch.uint8)
        return {
            "w": w, "fid_w": fid_w, "it_w": it_w, "icp": icp,
            "s_lens": s_lens, "counts": counts,
            "s_work": s_work, "s_recv_flat": s_recv_flat,
            "p_work": p_work, "p_recv_flat": p_recv_flat,
            "p_tids": p_tids, "p_shs": p_shs, "p_deps": p_deps, "p_rgba": p_rgba,
        }

    def _consume_stage(req: dict, st: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if st["s_work"] is not None:
            st["s_work"].wait()
        if st["p_work"] is not None:
            st["p_work"].wait()
        if st["counts"] is not None:
            st["s_recv_flat"], req["far_work"] = split_far_counts(
                st["s_recv_flat"], st["s_lens"], st["counts"], req["own_base_np"], rank,
            )
        t_c0 = time.perf_counter()
        H, W, tw, th_n, ntiles = req["H"], req["W"], req["tw"], req["th_n"], req["ntiles"]
        pv = req["pv"]
        tile_owner_cur = req["tile_owner_cur"]
        p_tids, p_shs, p_deps, p_rgba = st["p_tids"], st["p_shs"], st["p_deps"], st["p_rgba"]

        stream_be.wait_stream(stream_fe)
        stream_be.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream_be):
            rem_m2d, rem_con, rem_col, rem_opac, rem_dep, rem_bbox, rem_sh_fb = unpack_splats_gpu(
                st["s_recv_flat"], dev, stream_be,
            )
            rem_ptids, rem_pdeps, rem_pshs, rem_prgba = unpack_patches_gpu(
                st["p_recv_flat"], dev, torch.float16, stream_be,
            )
            loc_p_mask = (tile_owner_cur[p_tids.long()] == rank) if p_tids.numel() > 0 else torch.empty(0, dtype=torch.bool, device=dev)
            if p_tids.numel() > 0 and bool(loc_p_mask.any().item()):
                all_ptids = torch.cat([p_tids[loc_p_mask], rem_ptids], dim=0)
                all_pdeps = torch.cat([p_deps[loc_p_mask], rem_pdeps], dim=0)
                all_pshs = torch.cat([p_shs[loc_p_mask], rem_pshs], dim=0)
                all_prgba = torch.cat([p_rgba[loc_p_mask], rem_prgba], dim=0).contiguous()
            else:
                all_ptids, all_pdeps, all_pshs, all_prgba = rem_ptids, rem_pdeps, rem_pshs, rem_prgba

            patch_mask = build_bitpacked_patch_mask(all_ptids, all_pshs, ntiles, M, dev) if (all_ptids.numel() > 0 and mode in ("amortized", "raw_count")) else None

            n_loc_g = local_means.shape[0]
            if rem_m2d.shape[0] > 0:
                u_m2d = torch.cat([pv["m2d"], rem_m2d], dim=0).contiguous()
                u_con = torch.cat([pv["con"], rem_con], dim=0).contiguous()
                u_col = torch.cat([pv["col"], rem_col], dim=0).contiguous()
                u_opac = torch.cat([local_opacities, rem_opac], dim=0).contiguous()
                u_dep = torch.cat([pv["dep"], rem_dep], dim=0).contiguous()
            else:
                u_m2d, u_con, u_col, u_opac, u_dep = pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"]

            loc_s_mask = (tile_owner_cur[st["it_w"]] == rank) & (~st["icp"])
            loc_s_tiles = st["it_w"][loc_s_mask].long()
            loc_s_toks = st["fid_w"][loc_s_mask].to(torch.int32)
            rem_s_tiles, rem_s_toks = expand_remote_splats_with_dedup(
                rem_bbox, rem_sh_fb, tile_owner_cur, rank, tw, ntiles, M, patch_mask, n_loc_g, req["alive_mask"],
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

            t_tmax = torch.empty(ntiles, dtype=torch.float32, device=dev)
            t_cyc = torch.empty(ntiles, dtype=torch.int64, device=dev)
            own_mask_u8 = (tile_owner_cur == rank).to(torch.uint8).contiguous()
            ext.launch_unified_hybrid_compositor(
                H, W, th_n, tw, 1 if st["w"] == 0 else 0,
                toff, st_toks, u_m2d, u_con, u_col, u_opac,
                all_prgba, req["state_rgba"], req["out_rgb"], t_tmax, t_cyc, own_mask_u8,
            )
            req["tile_cyc_accum"] += torch.where(tile_owner_cur == rank, t_cyc.float(), torch.zeros_like(req["tile_cyc_accum"]))
        if st["w"] == 0 or st["w"] == W_stages - 1:
            stream_be.synchronize()
        return t_tmax, t_cyc, tcnt, (time.perf_counter() - t_c0) * 1000.0

    def _launch_request_frontend(cam_k: dict) -> dict:
        with torch.cuda.stream(stream_fe):
            pv = run_local_frontend(local_means, local_quats, local_scales, local_sh, sh_deg, cam_k, target_w)
            W, H, tw, th_n, ntiles = pv["W"], pv["H"], pv["tw"], pv["th_n"], pv["ntiles"]
            fid, itiles = pv["fid"], pv["itiles"]
            if retina_g_off is not None and retina_g_sh is not None:
                fid, itiles, g_sh = expand_retinags_intersections(fid, itiles, retina_g_off, retina_g_sh)
                my_sh_mask = (shard_to_node[g_sh] == rank)
                fid, itiles, g_sh = fid[my_sh_mask], itiles[my_sh_mask], g_sh[my_sh_mask]
                rc_dict = {"shard_aabbs": retina_aabbs, "cam_params": pv["cam_params"]}
            else:
                g_sh = local_shards[fid.long()].long() if fid.numel() > 0 else torch.empty(0, dtype=torch.long, device=dev)
                rc_dict = None

            z_isect = pv["dep"][fid.long()] if fid.numel() > 0 else torch.empty(0, dtype=torch.float32, device=dev)
            n_hist_bins = 256
            log_z_min, log_z_max = -4.0, 7.0
            if W_stages > 1 and z_isect.numel() > 0:
                lz = torch.log(z_isect.clamp(min=math.exp(log_z_min), max=math.exp(log_z_max)))
                b_idx = ((lz - log_z_min) / (log_z_max - log_z_min) * n_hist_bins).long().clamp(0, n_hist_bins - 1)
                z_hist_loc = torch.bincount(b_idx, minlength=n_hist_bins).float().cpu()
            else:
                z_hist_loc = torch.zeros(n_hist_bins, dtype=torch.float32)

            if partition_policy == "hybrid2d" and fid.numel() > 0:
                n_star = 2048.0 / 48.0
                pt_k = g_sh * ntiles + itiles.long()
                u_pt, inv_pt_w = torch.unique(pt_k, return_inverse=True)
                pt_c = torch.bincount(inv_pt_w, minlength=u_pt.numel()).float()
                pt_t = u_pt % ntiles
                pt_w = torch.where(pt_c > n_star, torch.full_like(pt_c, float(gamma)), pt_c)
                hyb_loc = torch.zeros(ntiles, dtype=torch.float32, device=dev)
                hyb_loc.scatter_add_(0, pt_t, pt_w)
                base_w_loc = hyb_loc.cpu()
            else:
                base_w_loc = pv["tcounts"].float().cpu()

            if tree is not None:
                bsp_ord = bsp_front_to_back_order(tree, pv["cam_pos_np"])
                bsp_rk_np = np.zeros(M, dtype=np.int32)
                for rki, sidi in enumerate(bsp_ord):
                    bsp_rk_np[sidi] = rki
                bsp_rank = torch.from_numpy(bsp_rk_np).to(dev)
            else:
                bsp_rank = torch.arange(M, dtype=torch.int32, device=dev)

        stream_fe.synchronize()
        agg_vec = torch.cat([base_w_loc, z_hist_loc], dim=0)
        dist.all_reduce(agg_vec, op=dist.ReduceOp.SUM)
        tc_global = agg_vec[:ntiles].numpy().astype(np.float64)
        z_hist_global = agg_vec[ntiles:].numpy().astype(np.float64)

        q_cuts = []
        if W_stages > 1 and float(z_hist_global.sum()) > 0.0:
            cdf = np.cumsum(z_hist_global) / float(z_hist_global.sum())
            bin_edges = np.linspace(log_z_min, log_z_max, n_hist_bins + 1)
            for s in range(1, W_stages):
                target_q = s / float(W_stages)
                bi = max(0, min(n_hist_bins - 1, int(np.searchsorted(cdf, target_q))))
                c_lo = cdf[bi - 1] if bi > 0 else 0.0
                frac = (target_q - c_lo) / max(1e-9, cdf[bi] - c_lo)
                q_cuts.append(float(math.exp(bin_edges[bi] + np.clip(frac, 0.0, 1.0) * (bin_edges[bi + 1] - bin_edges[bi]))))

        isect_stage = torch.zeros(fid.numel(), dtype=torch.int32, device=dev)
        if W_stages > 1 and fid.numel() > 0:
            for s_idx, zc in enumerate(q_cuts):
                isect_stage = torch.where(z_isect > zc, torch.full_like(isect_stage, s_idx + 1), isect_stage)

        prev_c = prev_hist_cyc_ref[0]
        if partition_policy == "static" or mode == "patch_only":
            own_base_np = static_grid_owners(th_n, tw, N)
        elif partition_policy == "lpt":
            own_base_np = lpt_tile_owners(tc_global, N)
        elif partition_policy == "hist2d" and prev_c is not None and len(prev_c) == ntiles:
            own_base_np = hybrid_2d_base_partition(np.maximum(prev_c.reshape(th_n, tw), 1.0), N)
        else:
            own_base_np = hybrid_2d_base_partition(np.maximum(tc_global.reshape(th_n, tw), 1.0), N)

        tile_owner_base = torch.from_numpy(own_base_np).to(dev).long()
        req = {
            "W": W, "H": H, "tw": tw, "th_n": th_n, "ntiles": ntiles,
            "pv": pv, "fid": fid, "itiles": itiles, "g_sh": g_sh, "rc_dict": rc_dict,
            "bsp_rank": bsp_rank, "isect_stage": isect_stage,
            "own_base_np": own_base_np, "tile_owner_base": tile_owner_base,
            "tile_owner_cur": tile_owner_base.clone(),
            "alive_mask": torch.ones(ntiles, dtype=torch.bool, device=dev),
            "state_rgba": torch.zeros((H, W, 4), dtype=torch.float32, device=dev),
            "out_rgb": torch.zeros((H, W, 3), dtype=torch.float32, device=dev),
            "tile_cyc_accum": torch.zeros(ntiles, dtype=torch.float32, device=dev),
        }
        # Post Stage-0 non-blocking Ethernet exchange immediately so it overlaps with previous view's backend!
        req["st0"] = _launch_stage(req, 0, stream_fe)
        return req

    def _finish_request_backend(req: dict) -> dict:
        H, W, tw, ntiles = req["H"], req["W"], req["tw"], req["ntiles"]
        own_base_np = req["own_base_np"]
        own_far_np = own_base_np.copy()
        n_migrated = 0
        far_start_stage = 2 if W_stages >= 3 else 1
        sync_work = None
        sync_buf_cpu = None

        # Consume Stage-0 (already in flight from frontend!)
        t_tmax0, t_cyc0, tcnt0, t_w0_ms = _consume_stage(req, req["st0"])
        n_advertised = 0
        if W_stages > 1 and (enable_skip or enable_offload):
            sync_work, sync_buf_cpu = launch_route(
                rank, N, own_base_np, t_tmax0, t_cyc0, tcnt0, req.get("far_work"),
                t_w0_ms, bw_gbps, fraction, beta, gamma,
                n_far=max(1, W_stages - far_start_stage),
            )

        for w in range(1, W_stages):
            if w == far_start_stage and sync_work is not None:
                sync_work.wait()
                skip_bm, own_far_np, _, n_migrated, n_advertised = resolve_route(
                    sync_buf_cpu, own_base_np, N, fraction, True, gamma, bw_gbps,
                    n_far=max(1, W_stages - far_start_stage),
                )
                if enable_skip:
                    req["alive_mask"] = torch.from_numpy(~skip_bm).to(dev)
                if n_migrated:
                    req["tile_owner_cur"] = torch.from_numpy(own_far_np).to(dev).long()
                    reset_helpers(req["state_rgba"], tw, own_base_np, own_far_np, rank, stream_be)
            st_w = _launch_stage(req, w, stream_be)
            _consume_stage(req, st_w)

        if n_migrated:
            return_far_tiles(ext, req["state_rgba"], req["out_rgb"], tw,
                             own_base_np, own_far_np, rank, N, torch.float16, stream_be)

        # True historical cycle feedback for Grendel-GS Hist-2D across concurrent views
        if partition_policy == "hist2d":
            stream_be.synchronize()
            cyc_cpu = req["tile_cyc_accum"].cpu()
            dist.all_reduce(cyc_cpu, op=dist.ReduceOp.SUM)
            prev_hist_cyc_ref[0] = cyc_cpu.numpy().astype(np.float64)

        return {"candidate_tiles": n_advertised, "n_migrated": n_migrated,
                "return_payload_bytes": n_migrated * PATCH_DATA_BYTES}

    batches = []
    for b_idx in range(min(n_cams, 6)):
        indices = [(b_idx + k) % n_cams for k in range(concurrent_k)]
        torch.cuda.synchronize()
        dist.barrier()
        t_b0 = time.perf_counter()

        # Preserve the six overlapping windows. Every request arrives at batch release.
        inflight = _launch_request_frontend(cams[indices[0]])
        samples, local_ms = [], []
        for k, vi in enumerate(indices):
            if k + 1 < concurrent_k:
                next_req = _launch_request_frontend(cams[indices[k + 1]])
            sample = _finish_request_backend(inflight)
            stream_be.synchronize()
            local_ms.append((time.perf_counter() - t_b0) * 1000.0)
            samples.append(dict(view_idx=vi, img_name=cams[vi].get("img_name", str(vi)), **sample))
            if k + 1 < concurrent_k:
                inflight = next_req
        # Reduce after the final completion to avoid a barrier per request.
        elapsed = torch.tensor(local_ms, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        for sample, ms in zip(samples, elapsed.tolist()):
            sample["completion_ms"] = ms
        batches.append(samples)

    return {
        **concurrent_summary(batches),
        "W_stages": int(W_stages),
        "enable_skip": bool(enable_skip),
        "enable_offload": bool(enable_offload),
        "partition_policy": partition_policy,
        "pipelined_overlap": True,
        "timing": "batch release to slowest rank completion, excluding reporting collectives",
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
    p.add_argument("--bw_gbps", type=float, default=10.0)
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--concurrent_views", type=int, default=1, help="Set K=16 for full W-stage pipelined concurrent serving")
    p.add_argument("--ablation", action="store_true", help="Run full 5-step decoupled ablation")
    p.add_argument("--audit", action="store_true", help="Run FP32-patch error decomposition & Eq. (3) over-selection audit")
    p.add_argument("--strict_all_shards", action="store_true", help="Include all active sparse/local shards in intra-stage depth-interval scanning")
    p.add_argument("--synthetic", action="store_true", help="Run self-contained synthetic 3DGS cloud without external datasets")
    p.add_argument("--out", default="results/cluster_distributed.json")
    args = p.parse_args()
    if args.trials < 1 or args.W < 1 or args.concurrent_views < 1 or not 0 <= args.offload_frac <= 1 or args.bw_gbps <= 0:
        p.error("Expected positive trials, W, K, bandwidth and an offload fraction in [0, 1]")

    rank, N = init_distributed()
    ext = load_flowgs_ext()
    lpips_eval = None if args.synthetic else (LPIPSEvaluator() if rank == 0 else None)
    data_root = Path(args.data_root)
    from flowgs.provenance import runtime_metadata
    results = {**runtime_metadata(), "world_size": N, "config": vars(args), "scenes": {}}
    scene_list = ["synthetic"] if args.synthetic else args.scenes

    for scene in scene_list:
        if args.synthetic:
            means, quats, scales, opacities, sh, views = make_synthetic_scene()
            if args.max_views > 0:
                views = views[:args.max_views]
            target_w = min(args.target_w, 640)
        else:
            sdir = data_root / scene
            # Load PLY on CPU for non-rank-0 workers so only rank's 1/N shards occupy device memory
            means, quats, scales, opacities, sh = load_ply(
                str(sdir / "point_cloud.ply"), device=("cuda" if rank == 0 else "cpu")
            )
            views = load_test_views(sdir, max_views=args.max_views if args.max_views > 0 else None)
            target_w = args.target_w
        n_scene = int(means.shape[0])
        sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1
        parts = prepare_rank_partitions(means, quats, scales, opacities, sh, rank, N, args.M)
        f_idx, f_lsh, f_s2n, f_tree = parts["flow"]
        u_idx, u_lsh, u_s2n, _ = parts["unif"]
        r_idx, r_lsh, r_s2n, r_tree, r_aabbs, r_off, r_sh = parts["retina"]

        # Slice only this rank's 1/N local shard tensors onto CUDA; free CPU full scene on non-rank-0 workers
        f_sel = f_idx if means.is_cuda else f_idx.cpu()
        u_sel = u_idx if means.is_cuda else u_idx.cpu()
        r_sel = r_idx if means.is_cuda else r_idx.cpu()
        fm, fq, fs, fo, fsh = means[f_sel].cuda().contiguous(), quats[f_sel].cuda().contiguous(), scales[f_sel].cuda().contiguous(), opacities[f_sel].cuda().contiguous(), sh[f_sel].cuda().contiguous()
        um, uq, us, uo, ush = means[u_sel].cuda().contiguous(), quats[u_sel].cuda().contiguous(), scales[u_sel].cuda().contiguous(), opacities[u_sel].cuda().contiguous(), sh[u_sel].cuda().contiguous()
        rm, rq, rs, ro, rsh = means[r_sel].cuda().contiguous(), quats[r_sel].cuda().contiguous(), scales[r_sel].cuda().contiguous(), opacities[r_sel].cuda().contiguous(), sh[r_sel].cuda().contiguous()
        if rank != 0:
            del means, quats, scales, opacities, sh
            torch.cuda.empty_cache()

        scene_rows = []
        prev_hist_cyc = None

        for vi, (cam, gt_path) in enumerate(views):
            ref_img, gt_img, single_ms = None, None, 0.0
            if rank == 0:
                ref_img, W_ref, H_ref, single_ms = render_single_gpu_ref(
                    means, quats, scales, opacities, sh, sh_deg, cam, target_w, trials=args.trials,
                )
                gt_img = load_gt_tensor(gt_path, W_ref, H_ref) if gt_path is not None else None
            dist.barrier()

            row = {"view_idx": vi, "img_name": cam.get("img_name", str(vi)), "single_orin_ms": single_ms}
            row["grendel_hist"], _, prev_hist_cyc = benchmark_distributed_view(
                ext, rank, N, N,
                um, uq, us, uo, ush,
                sh_deg, u_lsh, u_s2n, None, cam, target_w,
                "splat_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                trials=args.trials, partition_policy="hist2d", prev_tile_cyc=prev_hist_cyc,
                gt_img=gt_img, ref_img=ref_img, lpips_eval=lpips_eval, bw_gbps=args.bw_gbps,
            )
            row["grendel"], _, _ = benchmark_distributed_view(
                ext, rank, N, N,
                um, uq, us, uo, ush,
                sh_deg, u_lsh, u_s2n, None, cam, target_w,
                "splat_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                trials=args.trials, partition_policy="count2d",
                gt_img=gt_img, ref_img=ref_img, bw_gbps=args.bw_gbps,
            )
            row["lpt"], _, _ = benchmark_distributed_view(
                ext, rank, N, N,
                um, uq, us, uo, ush,
                sh_deg, u_lsh, u_s2n, None, cam, target_w,
                "splat_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                trials=args.trials, partition_policy="lpt",
                gt_img=gt_img, ref_img=ref_img, bw_gbps=args.bw_gbps,
            )
            row["retinags"], _, _ = benchmark_distributed_view(
                ext, rank, N, N,
                rm, rq, rs, ro, rsh,
                sh_deg, r_lsh, r_s2n, r_tree, cam, target_w,
                "patch_only", 1, async_pipeline=False, enable_skip=False, enable_offload=False,
                trials=args.trials, partition_policy="static",
                retina_aabbs=r_aabbs, retina_g_off=r_off, retina_g_sh=r_sh,
                gt_img=gt_img, ref_img=ref_img, lpips_eval=lpips_eval, bw_gbps=args.bw_gbps,
            )
            audit_route = {}
            row["flowgs"], rgb_fg, _ = benchmark_distributed_view(
                ext, rank, N, args.M,
                fm, fq, fs, fo, fsh,
                sh_deg, f_lsh, f_s2n, f_tree, cam, target_w,
                "amortized", args.W, async_pipeline=True, enable_skip=True, enable_offload=True,
                patch_first=True, offload_frac=args.offload_frac, beta=args.beta, gamma=args.gamma,
                trials=args.trials, partition_policy="hybrid2d",
                gt_img=gt_img, ref_img=ref_img, lpips_eval=lpips_eval,
                bw_gbps=args.bw_gbps, capture_route=audit_route,
                strict_all_shards=args.strict_all_shards,
            )
            if args.audit or args.ablation:
                # FP32 quality control replays the final FP16 route, including its skip set.
                row["flowgs_fp32_patch"], _, _ = benchmark_distributed_view(
                    ext, rank, N, args.M,
                    fm, fq, fs, fo, fsh,
                    sh_deg, f_lsh, f_s2n, f_tree, cam, target_w,
                    "amortized", args.W, async_pipeline=True, enable_skip=True, enable_offload=True,
                    patch_first=True, offload_frac=args.offload_frac, beta=args.beta, gamma=args.gamma,
                    trials=1, partition_policy="hybrid2d", patch_dtype=torch.float32, replay_route=audit_route,
                    audit_overselection=True,
                    gt_img=gt_img, ref_img=ref_img, bw_gbps=args.bw_gbps,
                    strict_all_shards=args.strict_all_shards,
                )
                if row["flowgs"]["route_tiles"] != row["flowgs_fp32_patch"]["route_tiles"]:
                    raise RuntimeError("Precision audit used different routes")
                # Replay uses identical (stage, shard, tile) routes and the FP16 selection
                # threshold. Its over-selection audit prices normal FP16 wire records.
                for key in ("overselect_groups", "total_remote_groups", "overselect_excess_bytes"):
                    row["flowgs"][key] = row["flowgs_fp32_patch"][key]
                row["flowgs"]["overselection_audited"] = True
            if args.ablation:
                for ab_name, ab_mode, ab_W, ab_ap, ab_sk, ab_of, ab_pf, ab_beta in [
                    ("b0_interleave", "splat_only", 1,      False, False, False, True,  args.beta),
                    ("b0_hybrid2d",   "splat_only", 1,      False, False, False, True,  args.beta),
                    ("m2_sched_only", "splat_only", args.W, True,  True,  True,  False, args.beta),
                    ("m1_raw",        "raw_count",  1,      False, False, False, True,  args.beta),
                    ("m1_amort",      "amortized",  1,      False, False, False, True,  args.beta),
                    ("m1_pipe_sync",  "amortized",  args.W, False, False, False, True,  args.beta),
                    ("m1_pipe",       "amortized",  args.W, True,  False, False, True,  args.beta),
                    ("m2_skip",       "amortized",  args.W, True,  True,  False, True,  args.beta),
                    ("m2_beta1",      "amortized",  args.W, True,  True,  True,  True,  1.0),
                    ("m2_agnostic",   "amortized",  args.W, True,  True,  True,  False, args.beta),
                ]:
                    row[ab_name], _, _ = benchmark_distributed_view(
                        ext, rank, N, args.M,
                        fm, fq, fs, fo, fsh,
                        sh_deg, f_lsh, f_s2n, f_tree, cam, target_w,
                        ab_mode, ab_W, async_pipeline=ab_ap, enable_skip=ab_sk, enable_offload=ab_of,
                        patch_first=ab_pf, offload_frac=args.offload_frac, beta=ab_beta, gamma=args.gamma,
                        trials=args.trials, partition_policy="count2d" if ab_name == "b0_interleave" else "hybrid2d",
                        gt_img=gt_img, ref_img=ref_img, bw_gbps=args.bw_gbps,
                    )
            scene_rows.append(row)
            if rank == 0:
                quality = f"{row['flowgs']['psnr_gt']:.2f}dB" if "psnr_gt" in row["flowgs"] else "n/a"
                print(
                    f"[{scene} {vi+1:2d}/{len(views)}] "
                    f"FlowGS={row['flowgs']['med_ms']:5.2f}ms ({row['flowgs']['total_bytes_mb']:4.1f}MB, "
                    f"GT={quality}, vsRef={row['flowgs'].get('psnr_vs_ref',0):.2f}dB) | "
                    f"Grendel={row['grendel_hist']['med_ms']:5.2f}ms | Retina={row['retinags']['med_ms']:5.2f}ms",
                    flush=True,
                )
        conc_out = {}
        if args.concurrent_views > 1:
            all_cams = [c for c, _ in views]
            conc_out["flowgs"] = benchmark_concurrent_batch(
                ext, rank, N, args.M,
                fm, fq, fs, fo, fsh,
                sh_deg, f_lsh, f_s2n, f_tree, all_cams, target_w,
                "amortized", args.W, concurrent_k=args.concurrent_views,
                async_pipeline=True, enable_skip=True, enable_offload=True,
                offload_frac=args.offload_frac, beta=args.beta, gamma=args.gamma,
                partition_policy="hybrid2d", bw_gbps=args.bw_gbps,
            )
            conc_out["grendel_hist"] = benchmark_concurrent_batch(
                ext, rank, N, N,
                um, uq, us, uo, ush,
                sh_deg, u_lsh, u_s2n, None, all_cams, target_w,
                "splat_only", 1, concurrent_k=args.concurrent_views,
                async_pipeline=False, enable_skip=False, enable_offload=False,
                partition_policy="hist2d", bw_gbps=args.bw_gbps,
            )
            conc_out["lpt"] = benchmark_concurrent_batch(
                ext, rank, N, N,
                um, uq, us, uo, ush,
                sh_deg, u_lsh, u_s2n, None, all_cams, target_w,
                "splat_only", 1, concurrent_k=args.concurrent_views,
                async_pipeline=False, enable_skip=False, enable_offload=False,
                partition_policy="lpt", bw_gbps=args.bw_gbps,
            )
            conc_out["retinags"] = benchmark_concurrent_batch(
                ext, rank, N, N,
                rm, rq, rs, ro, rsh,
                sh_deg, r_lsh, r_s2n, r_tree, all_cams, target_w,
                "patch_only", 1, concurrent_k=args.concurrent_views,
                async_pipeline=False, enable_skip=False, enable_offload=False,
                partition_policy="static", bw_gbps=args.bw_gbps,
                retina_aabbs=r_aabbs, retina_g_off=r_off, retina_g_sh=r_sh,
            )
        results["scenes"][scene] = {
            "num_gaussians": n_scene,
            "kd_build_time_s": parts["kd_build_s"],
            "retinags_boundary_dup_factor": parts["ret_dup"],
            "concurrent": conc_out,
            "views": scene_rows,
        }

    if rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"[DONE] Saved {N}-rank async distributed results to {out_p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
