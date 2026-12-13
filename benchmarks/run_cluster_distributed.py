#!/usr/bin/env python3
"""
FlowGS Multi-Node Distributed 3DGS Rendering Runtime & Evaluation Driver.

Launches via `torchrun` across N Ethernet-connected GPUs (e.g., 16-node Jetson AGX Orin 10GbE):
  torchrun --nnodes=16 --nproc_per_node=1 --node_rank=$RANK \
           --master_addr=$MASTER_IP --master_port=29500 \
           benchmarks/run_cluster_distributed.py --data_root $FLOWGS_DATA_ROOT

End-to-end distributed execution semantics (zero synthetic placeholders):
  1. Each rank r in [0, N) loads ONLY its assigned 1/N Gaussians (interleaved KD-Tree micro-shards
     for FlowGS, uniform 1/N Gaussians for Grendel-GS, or boundary-replicated KD-Tree sub-volume
     for RetinaGS) and runs `gsplat` frontend projection & tile binning locally.
  2. For each depth stage w in [0, W), each source rank executes hybrid gating, pre-blends dense
     partial-tiles into 2048 B FP16 patches on GPU, and serializes:
       - Unique remote 2D splats as exact 48 B records (means2d, conics, colors, opacity, depth,
         packed tile bbox, shard_id + fallback bit)
       - Remote FP16 patches as (tile_id, depth_or_rank, shard_id) header + 2048 B FP16 payload
  3. All ranks exchange serialized byte payloads via `torch.distributed.all_to_all_single`.
  4. Each receiver rank unpacks all remote splats and patches, builds the 1-bit `M_patch[m, tau]`
     deduplication mask, expands surviving remote splats onto owned tiles, merges them with local
     tokens, radix-sorts by (tile, depth), and runs `launch_unified_hybrid_compositor`.
  5. After Stage 0, ranks synchronize hardware residual transmittance `tile_Tmax` and cycles in one
     round, apply the early-exit skip bitmap, route Patch-First offloaded far-stage tiles to idle
     helpers (rendered from (0, 1)), exchange real 2048 B FP16 far-stage return patches in 1 hop,
     and apply `launch_associative_merge` on home peers.
  6. Rank 0 gathers the full distributed frame across all ranks and verifies PSNR/SSIM against
     ground truth and single-GPU FP32 `gsplat` reference, saving traceable per-view JSON logs.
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
    predict_remaining_load,
    schedule_far_offload,
)

SPLAT_WIRE_BYTES = 48        # 12 x 4 B: mx, my, c0, c1, c2, r, g, b, opac, depth, bbox_u32, shard_fb_u32
PATCH_HDR_BYTES = 12         # 3 x 4 B: tile_id(i32), depth_or_rank(f32), shard_id(i32)
PATCH_DATA_BYTES = 2048      # 16 x 16 x 4 x FP16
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


def all_to_all_bytes(send_bufs: list[torch.Tensor], world_size: int) -> tuple[torch.Tensor, list[int]]:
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
    return out_flat, recv_lens.tolist()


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
        "fid": fid, "itiles": itiles, "tcounts": tcounts,
        "cam_pos_np": cam_pos_np, "cam_params": make_cam_params_tensor(vm, Kmat),
    }


def pack_stage_payloads(
    N: int,
    rank: int,
    tw: int,
    fid_w: torch.Tensor,
    it_w: torch.Tensor,
    gsh_w: torch.Tensor,
    icp: torch.Tensor,
    is_remote: torch.Tensor,
    is_cand_patch: torch.Tensor,
    cur_owner: torch.Tensor,
    m2d: torch.Tensor,
    con: torch.Tensor,
    col: torch.Tensor,
    opac: torch.Tensor,
    dep: torch.Tensor,
    p_tids: torch.Tensor,
    p_deps: torch.Tensor,
    p_shs: torch.Tensor,
    p_rgba: torch.Tensor,
    p_tx_mask: torch.Tensor,
) -> tuple[list[torch.Tensor], int]:
    """
    Serialize exact 48 B remote 2D splats and 2048 B (+ 12 B hdr) remote FP16 patches per destination peer.
    Returns (send_bufs[N], wire_payload_bytes).
    """
    dev = fid_w.device
    rem_s = is_remote & (~icp)
    splat_by_dst: dict[int, np.ndarray] = {}
    wire_bytes = 0

    if bool(rem_s.any().item()):
        rfid = fid_w[rem_s].long()
        rit = it_w[rem_s].long()
        rsh = gsh_w[rem_s].long()
        rdst = cur_owner[rit].long()
        rfb = is_cand_patch[rem_s]

        # Deduplicate per (splat_id, dst_rank) and compute exact covered tile bbox [tx0..tx1] x [ty0..ty1]
        pair_k = rfid * N + rdst
        uniq_p, inv_p = torch.unique(pair_k, return_inverse=True)
        n_u = int(uniq_p.numel())
        u_fid = uniq_p // N
        u_dst = uniq_p % N

        tx = (rit % tw).to(torch.int32)
        ty = (rit // tw).to(torch.int32)
        tx_min = torch.full((n_u,), 1000000, dtype=torch.int32, device=dev).scatter_reduce_(0, inv_p, tx, reduce="amin", include_self=False)
        tx_max = torch.full((n_u,), -1, dtype=torch.int32, device=dev).scatter_reduce_(0, inv_p, tx, reduce="amax", include_self=False)
        ty_min = torch.full((n_u,), 1000000, dtype=torch.int32, device=dev).scatter_reduce_(0, inv_p, ty, reduce="amin", include_self=False)
        ty_max = torch.full((n_u,), -1, dtype=torch.int32, device=dev).scatter_reduce_(0, inv_p, ty, reduce="amax", include_self=False)

        # Representative shard_id + fallback bit (bit 31 = 1 if any intersection for this (splat, dst) is boundary fallback)
        u_sh = torch.zeros(n_u, dtype=torch.int32, device=dev)
        u_sh.scatter_(0, inv_p, rsh.to(torch.int32))
        u_fb = torch.zeros(n_u, dtype=torch.int32, device=dev).scatter_reduce_(
            0, inv_p, rfb.to(torch.int32), reduce="amax", include_self=False
        )

        # Pack 48 B = 12 x 4 B per unique remote splat on GPU -> single D2H transfer
        bbox_u32 = (
            (tx_min.clamp(0, 255).to(torch.int64) & 0xFF)
            | ((tx_max.clamp(0, 255).to(torch.int64) & 0xFF) << 8)
            | ((ty_min.clamp(0, 255).to(torch.int64) & 0xFF) << 16)
            | ((ty_max.clamp(0, 255).to(torch.int64) & 0xFF) << 24)
        ).to(torch.int32)
        sh_fb_u32 = (u_sh.to(torch.int64) | (u_fb.to(torch.int64) << 31)).to(torch.int32)

        recs = torch.empty((n_u, 12), dtype=torch.float32, device=dev)
        recs[:, 0:2] = m2d[u_fid]
        recs[:, 2:5] = con[u_fid]
        recs[:, 5:8] = col[u_fid]
        recs[:, 8] = opac[u_fid]
        recs[:, 9] = dep[u_fid]
        recs[:, 10] = bbox_u32.view(torch.float32)
        recs[:, 11] = sh_fb_u32.view(torch.float32)

        # Sort once by dst_rank for zero-copy per-destination slices
        dst_ord = torch.argsort(u_dst, stable=True)
        recs_cpu = recs[dst_ord].contiguous().view(torch.uint8).cpu().numpy().reshape(n_u, SPLAT_WIRE_BYTES)
        dst_cnts = torch.bincount(u_dst, minlength=N).cpu().numpy()
        off_s = 0
        for d in range(N):
            cnt = int(dst_cnts[d])
            if cnt > 0 and d != rank:
                splat_by_dst[d] = recs_cpu[off_s:off_s + cnt]
                wire_bytes += cnt * SPLAT_WIRE_BYTES
            off_s += cnt

    # Pack remote FP16 patches per destination peer
    patch_by_dst: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if p_tids.numel() > 0 and bool(p_tx_mask.any().item()):
        tx_idx = torch.where(p_tx_mask)[0]
        pt_tx = p_tids[tx_idx]
        pd_tx = p_deps[tx_idx]
        ps_tx = p_shs[tx_idx]
        pr_tx = p_rgba[tx_idx]
        p_dst = cur_owner[pt_tx.long()]
        p_ord = torch.argsort(p_dst, stable=True)
        hdr = torch.empty((tx_idx.numel(), 3), dtype=torch.int32, device=dev)
        hdr[:, 0] = pt_tx[p_ord].to(torch.int32)
        hdr[:, 1] = pd_tx[p_ord].to(torch.float32).view(torch.int32)
        hdr[:, 2] = ps_tx[p_ord].to(torch.int32)
        hdr_cpu = hdr.contiguous().view(torch.uint8).cpu().numpy().reshape(tx_idx.numel(), PATCH_HDR_BYTES)
        rgba_cpu = pr_tx[p_ord].contiguous().view(torch.uint8).cpu().numpy().reshape(tx_idx.numel(), PATCH_DATA_BYTES)
        p_cnts = torch.bincount(p_dst, minlength=N).cpu().numpy()
        off_p = 0
        for d in range(N):
            cnt = int(p_cnts[d])
            if cnt > 0 and d != rank:
                patch_by_dst[d] = (hdr_cpu[off_p:off_p + cnt], rgba_cpu[off_p:off_p + cnt])
                wire_bytes += cnt * PATCH_DATA_BYTES
            off_p += cnt

    send_bufs: list[torch.Tensor] = []
    for d in range(N):
        if d == rank:
            send_bufs.append(torch.empty(0, dtype=torch.uint8))
            continue
        s_arr = splat_by_dst.get(d)
        p_tup = patch_by_dst.get(d)
        ns = 0 if s_arr is None else s_arr.shape[0]
        np_cnt = 0 if p_tup is None else p_tup[0].shape[0]
        if ns == 0 and np_cnt == 0:
            send_bufs.append(torch.empty(0, dtype=torch.uint8))
            continue
        chunks = [np.frombuffer(struct.pack("<ii", ns, np_cnt), dtype=np.uint8)]
        if ns > 0:
            chunks.append(s_arr.reshape(-1))
        if np_cnt > 0:
            chunks.append(p_tup[0].reshape(-1))
            chunks.append(p_tup[1].reshape(-1))
        send_bufs.append(torch.from_numpy(np.concatenate(chunks).copy()))
    return send_bufs, wire_bytes


def unpack_stage_payloads(
    recv_flat: torch.Tensor,
    recv_lens: list[int],
    dev: torch.device,
):
    """Parse real received remote splat (48 B) and FP16 patch (12 B hdr + 2048 B) buffers onto GPU."""
    raw = recv_flat.numpy()
    s_chunks, ph_chunks, pr_chunks = [], [], []
    pos = 0
    for ln in recv_lens:
        if ln <= 0:
            continue
        seg = raw[pos:pos + ln]
        pos += ln
        ns, np_cnt = struct.unpack_from("<ii", seg, 0)
        off = 8
        if ns > 0:
            s_bytes = ns * SPLAT_WIRE_BYTES
            s_chunks.append(seg[off:off + s_bytes].reshape(ns, SPLAT_WIRE_BYTES))
            off += s_bytes
        if np_cnt > 0:
            h_bytes = np_cnt * PATCH_HDR_BYTES
            d_bytes = np_cnt * PATCH_DATA_BYTES
            ph_chunks.append(seg[off:off + h_bytes].reshape(np_cnt, PATCH_HDR_BYTES))
            off += h_bytes
            pr_chunks.append(seg[off:off + d_bytes].reshape(np_cnt, PATCH_DATA_BYTES))

    if s_chunks:
        s_np = np.concatenate(s_chunks, axis=0)
        s_f32 = torch.from_numpy(s_np.view(np.float32).copy()).to(dev)
        rem_m2d = s_f32[:, 0:2].contiguous()
        rem_con = s_f32[:, 2:5].contiguous()
        rem_col = s_f32[:, 5:8].contiguous()
        rem_opac = s_f32[:, 8].contiguous()
        rem_dep = s_f32[:, 9].contiguous()
        rem_bbox = s_f32[:, 10].contiguous().view(torch.int32)
        rem_sh_fb = s_f32[:, 11].contiguous().view(torch.int32)
    else:
        rem_m2d = torch.empty((0, 2), dtype=torch.float32, device=dev)
        rem_con = torch.empty((0, 3), dtype=torch.float32, device=dev)
        rem_col = torch.empty((0, 3), dtype=torch.float32, device=dev)
        rem_opac = torch.empty(0, dtype=torch.float32, device=dev)
        rem_dep = torch.empty(0, dtype=torch.float32, device=dev)
        rem_bbox = torch.empty(0, dtype=torch.int32, device=dev)
        rem_sh_fb = torch.empty(0, dtype=torch.int32, device=dev)

    if ph_chunks:
        ph_np = np.concatenate(ph_chunks, axis=0).view(np.int32).copy()
        pr_np = np.concatenate(pr_chunks, axis=0).view(np.float16).copy()
        ph_g = torch.from_numpy(ph_np).to(dev)
        rem_ptids = ph_g[:, 0].contiguous()
        rem_pdeps = ph_g[:, 1].contiguous().view(torch.float32)
        rem_pshs = ph_g[:, 2].contiguous()
        rem_prgba = torch.from_numpy(pr_np).reshape(-1, 256, 4).to(dev).contiguous()
    else:
        rem_ptids = torch.empty(0, dtype=torch.int32, device=dev)
        rem_pdeps = torch.empty(0, dtype=torch.float32, device=dev)
        rem_pshs = torch.empty(0, dtype=torch.int32, device=dev)
        rem_prgba = torch.empty((0, 256, 4), dtype=torch.float16, device=dev)

    return (
        rem_m2d, rem_con, rem_col, rem_opac, rem_dep, rem_bbox, rem_sh_fb,
        rem_ptids, rem_pdeps, rem_pshs, rem_prgba,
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

    # Vectorized expansion on GPU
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
    offload_frac: float = 0.05,
    beta: float = 0.25,
    gamma: float = 20.0,
    trials: int = 3,
    retina_aabbs: torch.Tensor | None = None,
    retina_g_off: torch.Tensor | None = None,
    retina_g_sh: torch.Tensor | None = None,
    gt_img: torch.Tensor | None = None,
    ref_img: torch.Tensor | None = None,
):
    """Execute real N-node distributed rendering with full remote payload compositing & quality audit."""
    dev = local_means.device
    times_ms = []
    bytes_mb_last = 0.0
    n_migrated_last = 0
    dead_pct_last = 0.0
    final_full_rgb = None

    for t_idx in range(trials):
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()

        # 1) Local Frontend Projection on rank's 1/N Gaussians
        pv = run_local_frontend(local_means, local_quats, local_scales, local_sh, sh_deg, cam, target_w)
        W, H, tw, th_n, ntiles = pv["W"], pv["H"], pv["tw"], pv["th_n"], pv["ntiles"]

        # Aggregate global per-tile counts for 2D base partition (or static grid for RetinaGS)
        tc_cpu = pv["tcounts"].cpu()
        dist.all_reduce(tc_cpu, op=dist.ReduceOp.SUM)
        if mode == "patch_only":
            own_base_np = static_grid_owners(th_n, tw, N)
        else:
            own_base_np = hybrid_2d_base_partition(np.maximum(tc_cpu.numpy().astype(np.float64).reshape(th_n, tw), 1.0), N)
        tile_owner_base = torch.from_numpy(own_base_np).to(dev).long()
        tile_owner_cur = tile_owner_base.clone()

        # Prepare intersections & BSP rank
        if mode == "patch_only" and retina_g_off is not None and retina_g_sh is not None:
            fid, itiles, g_sh = expand_retinags_intersections(pv["fid"], pv["itiles"], retina_g_off, retina_g_sh)
            # Keep only shards owned by this rank
            my_sh_mask = (shard_to_node[g_sh] == rank)
            fid, itiles, g_sh = fid[my_sh_mask], itiles[my_sh_mask], g_sh[my_sh_mask]
            rc_dict = {"shard_aabbs": retina_aabbs, "cam_params": pv["cam_params"]}
        else:
            fid = pv["fid"]
            itiles = pv["itiles"]
            g_sh = local_shards[fid.long()].long()
            rc_dict = None

        if tree is not None:
            bsp_ord = bsp_front_to_back_order(tree, pv["cam_pos_np"])
            bsp_rk_np = np.zeros(M, dtype=np.int32)
            for rk, sid_i in enumerate(bsp_ord):
                bsp_rk_np[sid_i] = rk
            bsp_rank = torch.from_numpy(bsp_rk_np).to(dev)
        else:
            bsp_rank = torch.arange(M, dtype=torch.int32, device=dev)

        # Strict camera view-depth quantile stage cuts (agreed globally across ranks)
        isect_stage = torch.zeros(fid.numel(), dtype=torch.int32, device=dev)
        if W_stages > 1:
            if fid.numel() > 0:
                z_isect = pv["dep"][fid.long()]
                step_sub = max(1, z_isect.numel() // 16384)
                z_sub = z_isect[::step_sub]
                q_local = torch.tensor(
                    [float(torch.quantile(z_sub, s / float(W_stages)).item()) for s in range(1, W_stages)],
                    dtype=torch.float32,
                )
            else:
                q_local = torch.zeros(W_stages - 1, dtype=torch.float32)
            dist.all_reduce(q_local, op=dist.ReduceOp.SUM)
            q_cuts = (q_local / float(N)).tolist()
            if fid.numel() > 0:
                for s_idx, zc in enumerate(q_cuts):
                    isect_stage = torch.where(z_isect > zc, torch.full_like(isect_stage, s_idx + 1), isect_stage)

        # 2) Depth-staged hybrid transfer, real remote unpacking, unified compositing & offloading
        state_rgba = torch.zeros((H, W, 4), dtype=torch.float32, device=dev)
        out_rgb = torch.zeros((H, W, 3), dtype=torch.float32, device=dev)
        total_tx_bytes = 0
        far_start_stage = 2 if W_stages >= 3 else 1
        alive_mask_gpu = torch.ones(ntiles, dtype=torch.bool, device=dev)
        own_far_np = own_base_np.copy()
        moved_mask = np.zeros(ntiles, dtype=bool)
        n_migrated = 0
        dead_pct = 0.0
        w0_tmax_global = np.ones(ntiles, dtype=np.float64)
        w0_cyc_global = np.zeros(ntiles, dtype=np.float64)
        w0_tok_global = np.zeros(ntiles, dtype=np.float64)

        for w in range(W_stages):
            if w == far_start_stage and W_stages > 1 and mode == "amortized":
                # Apply synchronized Stage-0 skip bitmap and Patch-First far-stage routing
                tile_owner_cur = torch.from_numpy(own_far_np).to(dev).long()
                # Initialize helper tiles (own_far == rank != own_base) to (0, 0, 0, 1.0)
                helper_tiles = np.where(moved_mask & (own_far_np == rank) & (own_base_np != rank))[0]
                if len(helper_tiles) > 0:
                    for ht in helper_tiles:
                        ty_h, tx_h = divmod(int(ht), tw)
                        y0, y1 = ty_h * 16, min(H, (ty_h + 1) * 16)
                        x0, x1 = tx_h * 16, min(W, (tx_h + 1) * 16)
                        state_rgba[y0:y1, x0:x1, :3] = 0.0
                        state_rgba[y0:y1, x0:x1, 3] = 1.0

            mw = (isect_stage == w) & alive_mask_gpu[itiles]
            fid_w = fid[mw]
            it_w = itiles[mw]
            gsh_w = g_sh[mw]

            sel = select_hybrid_representation(
                fid_w, it_w, gsh_w, shard_to_node, tile_owner_cur,
                ntiles=ntiles, num_nodes=N, mode=mode,
                use_interval_split=(mode == "amortized"),
                patch_include_local=(rc_dict is not None),
            )
            icp = sel["isect_in_core_patch"]
            core_idx = torch.where(icp)[0]

            # Source-side GPU FP16 patch pre-blending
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
                p_deps = torch.empty(0, dtype=torch.float32, device=dev)
                p_shs = torch.empty(0, dtype=torch.int32, device=dev)
                p_rgba = torch.empty((0, 256, 4), dtype=torch.float16, device=dev)
                p_tx_mask = torch.empty(0, dtype=torch.bool, device=dev)

            # Exact per-intersection fallback bit (only true narrow-interval fallbacks bypass M_patch dedup)
            is_cand_patch = sel["isect_is_fallback"]

            # Pack real 48 B remote splats + 2048 B remote FP16 patches and exchange via All-to-All
            send_bufs, stage_wire_b = pack_stage_payloads(
                N, rank, tw, fid_w, it_w, gsh_w, icp, sel["is_remote"], is_cand_patch,
                tile_owner_cur, pv["m2d"], pv["con"], pv["col"], local_opacities, pv["dep"],
                p_tids, p_deps, p_shs, p_rgba, p_tx_mask,
            )
            total_tx_bytes += stage_wire_b
            recv_flat, recv_lens = all_to_all_bytes(send_bufs, N)
            (
                rem_m2d, rem_con, rem_col, rem_opac, rem_dep, rem_bbox, rem_sh_fb,
                rem_ptids, rem_pdeps, rem_pshs, rem_prgba,
            ) = unpack_stage_payloads(recv_flat, recv_lens, dev)

            # Combine local + received remote patches for tiles owned by `rank`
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

            # Combine local splats (for owned tiles) + unpacked remote splats into unified buffer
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

            # Build single depth-ordered 32-bit mixed token stream (bit 31 = 1 for FP16 patch)
            n_all_p = int(all_ptids.numel())
            if n_all_p > 0:
                p_toks = (torch.arange(n_all_p, dtype=torch.int64, device=dev) | 0x80000000).to(torch.int32)
                all_tiles = torch.cat([s_tiles, all_ptids.long()], dim=0)
                all_toks = torch.cat([s_toks, p_toks], dim=0)
                if mode == "patch_only":
                    # Exact BSP front-to-back order across RetinaGS spatial sub-models
                    all_rk = all_pdeps.long()
                    s_rk = torch.zeros_like(s_tiles)
                    sort_keys = (all_tiles << 32) | torch.cat([s_rk, all_rk], dim=0)
                else:
                    all_deps = torch.cat([s_deps, all_pdeps], dim=0)
                    dep_u32 = all_deps.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                    sort_keys = (all_tiles << 32) | dep_u32
            else:
                all_tiles = s_tiles
                all_toks = s_toks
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

            # Single-round Stage-0 transmittance & load sync over Ethernet (FlowGS only)
            if w == 0 and W_stages > 1 and mode == "amortized":
                my_tile_f = (tile_owner_base == rank)
                loc_tmax = torch.where(my_tile_f, t_tmax, torch.zeros_like(t_tmax)).cpu()
                loc_cyc = torch.where(my_tile_f, t_cyc.float(), torch.zeros_like(t_tmax)).cpu()
                loc_tok = torch.where(my_tile_f, tcnt.float(), torch.zeros_like(t_tmax)).cpu()
                dist.all_reduce(loc_tmax, op=dist.ReduceOp.SUM)
                dist.all_reduce(loc_cyc, op=dist.ReduceOp.SUM)
                dist.all_reduce(loc_tok, op=dist.ReduceOp.SUM)
                w0_tmax_global = loc_tmax.numpy().astype(np.float64)
                w0_cyc_global = loc_cyc.numpy().astype(np.float64)
                w0_tok_global = loc_tok.numpy().astype(np.float64)

                skip_bm = w0_tmax_global <= 1e-4
                dead_pct = float(skip_bm.mean() * 100.0)
                alive_mask_gpu = torch.from_numpy(~skip_bm).to(dev)

                # Estimate remaining far-stage splat & patch counts globally across ranks
                far_m = (isect_stage >= far_start_stage) & alive_mask_gpu[itiles]
                if bool(far_m.any().item()):
                    sel_f = select_hybrid_representation(
                        fid[far_m], itiles[far_m], g_sh[far_m], shard_to_node, tile_owner_base,
                        ntiles=ntiles, num_nodes=N, mode="amortized", use_interval_split=True,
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
                dist.all_reduce(rs_loc, op=dist.ReduceOp.SUM)
                dist.all_reduce(rp_loc, op=dist.ReduceOp.SUM)
                rem_s_np = rs_loc.numpy().astype(np.float64)
                rem_p_np = rp_loc.numpy().astype(np.float64)

                pred_cyc, _ = predict_remaining_load(
                    w0_tmax_global, rem_s_np, rem_p_np, w0_cyc_global, w0_tok_global,
                    beta=beta, gamma=gamma, eps=1e-4,
                )
                own_far_np, moved_mask, n_migrated, sync_b = schedule_far_offload(
                    own_base_np, w0_cyc_global, pred_cyc, rem_p_np,
                    rem_splat_cnt=rem_s_np, num_nodes=N, offload_frac=offload_frac,
                    patch_first=True, gamma=gamma,
                )
                total_tx_bytes += int(sync_b // max(1, N))

        # 3) Real 1-hop 2 KB FP16 far-stage patch return from helpers + CUDA associative merge on home peers
        if n_migrated > 0:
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

            ret_recv, ret_lens = all_to_all_bytes(ret_send, N)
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
                ext.launch_associative_merge(H, W, tw, mig_tids_g, mig_rgba_g, state_rgba, out_rgb)

        torch.cuda.synchronize()
        dist.barrier()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if t_idx >= 1 or trials == 1:
            times_ms.append(dt_ms)

        tx_sum = torch.tensor([total_tx_bytes], dtype=torch.int64)
        dist.all_reduce(tx_sum, op=dist.ReduceOp.SUM)
        bytes_mb_last = float(tx_sum.item()) / 1e6
        n_migrated_last = int(n_migrated)
        dead_pct_last = float(dead_pct)

        # On the final trial, assemble exact full frame across ranks onto Rank 0 for quality verification
        if t_idx == trials - 1:
            own_2d = own_base_np.reshape(th_n, tw)
            pix_own = np.repeat(np.repeat(own_2d, 16, axis=0), 16, axis=1)[:H, :W]
            my_pix = torch.from_numpy((pix_own == rank).astype(np.float32)).to(dev).unsqueeze(-1)
            masked_rgb = (out_rgb.clamp(0.0, 1.0) * my_pix).cpu()
            dist.reduce(masked_rgb, dst=0, op=dist.ReduceOp.SUM)
            if rank == 0:
                final_full_rgb = masked_rgb.to(dev)

    out_rec = {
        "med_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "total_bytes_mb": bytes_mb_last,
        "n_migrated": n_migrated_last,
        "w0_dead_tile_pct": dead_pct_last,
    }
    if rank == 0 and final_full_rgb is not None:
        if ref_img is not None:
            out_rec["psnr_vs_ref"] = float(compute_psnr(final_full_rgb, ref_img))
            out_rec["max_abs_err_vs_ref"] = float((final_full_rgb - ref_img).abs().max().item())
        if gt_img is not None:
            out_rec["psnr_gt"] = float(compute_psnr(final_full_rgb, gt_img))
            out_rec["ssim_gt"] = float(compute_ssim(final_full_rgb, gt_img))
    return out_rec, final_full_rgb


def render_single_gpu_ref(means, quats, scales, opacities, sh, sh_deg, cam, target_w):
    vm, Kmat, W, H = cam_to_viewmat_K(cam, target_w=target_w)
    tw, th_n = (W + 15) // 16, (H + 15) // 16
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
    return ref_rgb[0].clamp(0.0, 1.0), W, H


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "stump", "treehill", "flowers", "drjohnson"])
    p.add_argument("--max_views", type=int, default=0)
    p.add_argument("--target_w", type=int, default=1920)
    p.add_argument("--M", type=int, default=128)
    p.add_argument("--W", type=int, default=4)
    p.add_argument("--offload_frac", type=float, default=0.05)
    p.add_argument("--trials", type=int, default=3)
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
        scales_np = scales.cpu().numpy()
        sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1

        s_flow_np, tree_flow, s2n_flow_np, _ = build_kdtree_microshards(means_np, M=args.M, N=N)
        s_sl_np, tree_sl, s2n_sl_np, _ = build_kdtree_microshards(means_np, M=N, N=N)
        aabbs_sl_np, g_off_sl_np, g_sh_sl_np, _ = build_retinags_boundary_membership(
            means_np, scales_np, tree_sl, M=N, sigma_mult=3.33,
        )
        rng_u = np.random.default_rng(42)
        s_unif_np = (rng_u.permutation(n_gauss) % N).astype(np.int32)

        # Slice ONLY rank's assigned Gaussians per baseline (RetinaGS includes boundary duplicates owned by rank)
        flow_owner = s2n_flow_np[s_flow_np]
        flow_idx = torch.from_numpy(np.where(flow_owner == rank)[0]).cuda()
        flow_lsh = torch.from_numpy(s_flow_np[flow_owner == rank]).cuda()

        unif_idx = torch.from_numpy(np.where(s_unif_np == rank)[0]).cuda()
        unif_lsh = torch.full((unif_idx.numel(),), rank, dtype=torch.int32, device="cuda")

        # For RetinaGS, find all Gaussians whose boundary-replicated shards include `rank`
        ret_counts = np.diff(g_off_sl_np)
        ret_g_rep = np.repeat(np.arange(n_gauss, dtype=np.int32), ret_counts)
        ret_own_mask = (s2n_sl_np[g_sh_sl_np] == rank)
        ret_my_g = np.unique(ret_g_rep[ret_own_mask])
        ret_idx = torch.from_numpy(ret_my_g).cuda()
        # Local CSR for RetinaGS Gaussians owned by `rank`
        ret_g_map = np.full(n_gauss, -1, dtype=np.int32)
        ret_g_map[ret_my_g] = np.arange(len(ret_my_g), dtype=np.int32)
        ret_my_pairs_g = ret_g_map[ret_g_rep[ret_own_mask]]
        ret_my_pairs_s = g_sh_sl_np[ret_own_mask]
        ret_loc_cnts = np.bincount(ret_my_pairs_g, minlength=len(ret_my_g))
        ret_loc_off = np.zeros(len(ret_my_g) + 1, dtype=np.int64)
        ret_loc_off[1:] = np.cumsum(ret_loc_cnts)
        ret_loc_off_g = torch.from_numpy(ret_loc_off).cuda()
        ret_loc_sh_g = torch.from_numpy(ret_my_pairs_s.astype(np.int32)).cuda()
        aabbs_sl_g = torch.from_numpy(aabbs_sl_np).cuda()

        s2n_flow_g = torch.from_numpy(s2n_flow_np).cuda()
        s2n_unif_g = torch.arange(N, dtype=torch.long, device="cuda")
        s2n_sl_g = torch.from_numpy(s2n_sl_np).cuda()

        views = load_test_views(sdir, max_views=args.max_views if args.max_views > 0 else None)
        scene_rows = []

        for vi, (cam, gt_path) in enumerate(views):
            ref_img, gt_img = None, None
            if rank == 0:
                ref_img, W_ref, H_ref = render_single_gpu_ref(means, quats, scales, opacities, sh, sh_deg, cam, args.target_w)
                gt_img = load_gt_tensor(gt_path, W_ref, H_ref)
            dist.barrier()

            row = {"view_idx": vi, "img_name": cam.get("img_name", str(vi))}
            row["flowgs"], rgb_fg = benchmark_distributed_view(
                ext, rank, N, args.M,
                means[flow_idx], quats[flow_idx], scales[flow_idx], opacities[flow_idx].contiguous(), sh[flow_idx],
                sh_deg, flow_lsh, s2n_flow_g, tree_flow, cam, args.target_w,
                "amortized", args.W, offload_frac=args.offload_frac, trials=args.trials,
                gt_img=gt_img, ref_img=ref_img,
            )
            row["flowgs_no_offload"], rgb_no = benchmark_distributed_view(
                ext, rank, N, args.M,
                means[flow_idx], quats[flow_idx], scales[flow_idx], opacities[flow_idx].contiguous(), sh[flow_idx],
                sh_deg, flow_lsh, s2n_flow_g, tree_flow, cam, args.target_w,
                "amortized", args.W, offload_frac=0.0, trials=1,
                gt_img=gt_img, ref_img=ref_img,
            )
            if rank == 0 and rgb_fg is not None and rgb_no is not None:
                row["offload_vs_no_offload_psnr"] = float(compute_psnr(rgb_fg, rgb_no))
                row["offload_vs_no_offload_max_err"] = float((rgb_fg - rgb_no).abs().max().item())
            row["grendel"], _ = benchmark_distributed_view(
                ext, rank, N, N,
                means[unif_idx], quats[unif_idx], scales[unif_idx], opacities[unif_idx].contiguous(), sh[unif_idx],
                sh_deg, unif_lsh, s2n_unif_g, None, cam, args.target_w,
                "splat_only", 1, offload_frac=0.0, trials=args.trials,
                gt_img=gt_img, ref_img=ref_img,
            )
            row["retinags"], _ = benchmark_distributed_view(
                ext, rank, N, N,
                means[ret_idx], quats[ret_idx], scales[ret_idx], opacities[ret_idx].contiguous(), sh[ret_idx],
                sh_deg, torch.zeros(ret_idx.numel(), dtype=torch.int32, device="cuda"),
                s2n_sl_g, tree_sl, cam, args.target_w,
                "patch_only", 1, offload_frac=0.0, trials=args.trials,
                retina_aabbs=aabbs_sl_g, retina_g_off=ret_loc_off_g, retina_g_sh=ret_loc_sh_g,
                gt_img=gt_img, ref_img=ref_img,
            )
            scene_rows.append(row)
            if rank == 0:
                print(
                    f"[{scene} {vi+1:2d}/{len(views)}] "
                    f"FlowGS={row['flowgs']['med_ms']:5.1f}ms ({row['flowgs']['total_bytes_mb']:4.1f}MB, "
                    f"GT={row['flowgs'].get('psnr_gt',0):.2f}dB, vsRef={row['flowgs'].get('psnr_vs_ref',0):.2f}dB, mig={row['flowgs']['n_migrated']}) | "
                    f"Grendel={row['grendel']['med_ms']:5.1f}ms (vsRef={row['grendel'].get('psnr_vs_ref',0):.2f}dB) | "
                    f"Retina={row['retinags']['med_ms']:5.1f}ms (vsRef={row['retinags'].get('psnr_vs_ref',0):.2f}dB)",
                    flush=True,
                )
        results["scenes"][scene] = scene_rows

    if rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2))
        print(f"[DONE] Saved {N}-node real-payload distributed benchmark to {out_p}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
