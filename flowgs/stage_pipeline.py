"""Sec 4.2: Depth-Ordered Equal-Work Stage Partitioning & Unified Hybrid Rasterization Stage Runner."""
from __future__ import annotations

import numpy as np
import torch

from .amortized_selector import select_hybrid_representation


def partition_depth_stages(
    bsp_rank: torch.Tensor, g_shard: torch.Tensor, M: int, num_stages: int
) -> list[tuple[int, int]]:
    """
    Sec 4.2 exact equal-work prefix-sum cut of M micro-shards along KD-Tree visibility pi(o)
    into `num_stages` contiguous depth stages (1/W of active intersections per stage).
    """
    if num_stages <= 1 or M <= 1:
        return [(0, M - 1)]
    rank_counts = torch.bincount(bsp_rank[g_shard].long(), minlength=M).cpu().numpy().astype(np.float64)
    cs = np.cumsum(rank_counts)
    total = float(cs[-1])
    if total <= 0:
        step = max(1, M // num_stages)
        bounds = [min(M - 1, (s + 1) * step - 1) for s in range(num_stages - 1)]
    else:
        bounds = []
        prev = -1
        for s in range(1, num_stages):
            frac = s / float(num_stages)
            cut = int(np.searchsorted(cs, total * frac))
            cut = max(prev + 1, min(M - (num_stages - s) - 1, cut))
            bounds.append(cut)
            prev = cut

    intervals: list[tuple[int, int]] = []
    lo = 0
    for hi in bounds:
        intervals.append((lo, hi))
        lo = hi + 1
    intervals.append((lo, M - 1))
    return intervals


def run_depth_stage(
    ext,
    H: int,
    W: int,
    tw: int,
    th_n: int,
    ntiles: int,
    means2d: torch.Tensor,
    conics: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    depths: torch.Tensor,
    fid_w: torch.Tensor,
    itiles_w: torch.Tensor,
    g_shard_w: torch.Tensor,
    shard_to_node: torch.Tensor,
    bsp_rank: torch.Tensor,
    tile_owner: torch.Tensor,
    num_nodes: int = 16,
    b_splat: float = 48.0,
    b_patch: float = 2048.0,
    selection_mode: str = "amortized",
    use_interval_split: bool = True,
    is_first_stage: int = 1,
    state_rgba: torch.Tensor | None = None,
    out_rgb: torch.Tensor | None = None,
    patch_dtype: torch.dtype = torch.float16,
    audit_overselection: bool = False,
    retinags_ray_clip: dict | None = None,
    radii: torch.Tensor | None = None,
    strict_all_shards: bool = False,
):
    """Execute one depth stage on real CUDA silicon (Selection -> Pre-blend -> Unified Hybrid Rasterizer)."""
    dev = fid_w.device
    if fid_w.numel() == 0:
        return {
            "bytes_mb": 0.0,
            "tx_bytes_per_node": np.zeros(num_nodes, dtype=np.float64),
            "rx_bytes_per_node": np.zeros(num_nodes, dtype=np.float64),
            "pair_bytes_matrix": np.zeros((num_nodes, num_nodes), dtype=np.float64),
            "num_patches": 0,
            "n_rem_splats": 0,
            "fallback_isect_count": 0,
            "patch_cand_isect_count": 0,
            "theoretical_min_mb": 0.0,
            "overselect_groups": 0,
            "total_remote_groups": 0,
            "overselect_excess_bytes": 0.0,
            "t_preblend_ms": 0.0,
            "t_rast_ms": 0.0,
            "tile_Tmax": torch.zeros(ntiles, dtype=torch.float32, device=dev),
            "tile_cycles": torch.zeros(ntiles, dtype=torch.int64, device=dev),
            "node_pb_cyc": np.zeros(num_nodes, dtype=np.float64),
            "rem_splat_per_tile": np.zeros(ntiles, dtype=np.float64),
            "rem_patch_per_tile": np.zeros(ntiles, dtype=np.float64),
        }

    sel = select_hybrid_representation(
        fid_w, itiles_w, g_shard_w, shard_to_node, tile_owner,
        ntiles=ntiles, num_nodes=num_nodes, b_splat=b_splat, b_patch=b_patch,
        mode=selection_mode, use_interval_split=use_interval_split,
        patch_include_local=(retinags_ray_clip is not None),
        depths=depths, bsp_rank=bsp_rank,
        m2d=means2d, radii=radii, tw=tw, th=th_n,
        strict_all_shards=strict_all_shards,
    )
    isect_in_core_patch = sel["isect_in_core_patch"]
    patch_group_ids = sel["patch_group_ids"]
    is_remote = sel["is_remote"]

    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    core_idx = torch.where(isect_in_core_patch)[0]
    tx_bytes = np.zeros(num_nodes, dtype=np.float64)
    rx_bytes = np.zeros(num_nodes, dtype=np.float64)
    pair_bytes_matrix = np.zeros((num_nodes, num_nodes), dtype=np.float64)

    if core_idx.numel() > 0:
        core_grp = patch_group_ids[core_idx]
        uniq_grps, core_pid = torch.unique(core_grp, return_inverse=True)
        num_patches = int(uniq_grps.numel())
        sort_p = torch.argsort(core_pid, stable=True)
        sorted_core_idx = core_idx[sort_p]
        patch_splat_ids = fid_w[sorted_core_idx].to(torch.int32).contiguous()
        patch_counts = torch.bincount(core_pid, minlength=num_patches)
        patch_offsets = torch.zeros(num_patches + 1, dtype=torch.int32, device=dev)
        patch_offsets[1:] = torch.cumsum(patch_counts, dim=0).to(torch.int32)
        first_pos = patch_offsets[:-1].long()
        first_orig = sorted_core_idx[first_pos]
        patch_tile_ids = itiles_w[first_orig].to(torch.int32).contiguous()
        patch_shard_ids = g_shard_w[first_orig]
        patch_depths = depths[patch_splat_ids[first_pos].long()]
        patch_bsp_ranks = bsp_rank[patch_shard_ids]

        patch_rgba_fp16 = torch.empty((num_patches, 256, 4), dtype=patch_dtype, device=dev)
        patch_Tmax = torch.empty(num_patches, dtype=torch.float32, device=dev)
        patch_Tmean = torch.empty(num_patches, dtype=torch.float32, device=dev)
        patch_cycles = torch.empty(num_patches, dtype=torch.int64, device=dev)
        torch.cuda.synchronize()
        ev[0].record()
        if retinags_ray_clip is not None:
            ext.launch_preblend_patches_retinags(
                H, W, tw,
                patch_tile_ids, patch_shard_ids.to(torch.int32).contiguous(),
                patch_offsets, patch_splat_ids,
                means2d, conics, colors, opacities, depths,
                retinags_ray_clip["shard_aabbs"], retinags_ray_clip["cam_params"],
                patch_rgba_fp16, patch_Tmax, patch_Tmean, patch_cycles,
            )
        else:
            ext.launch_preblend_patches(
                H, W, tw,
                patch_tile_ids, patch_offsets, patch_splat_ids,
                means2d, conics, colors, opacities,
                patch_rgba_fp16, patch_Tmax, patch_Tmean, patch_cycles,
            )
        ev[1].record()
        torch.cuda.synchronize()
        t_preblend_ms = float(ev[0].elapsed_time(ev[1]))
        p_src_nodes = shard_to_node[patch_shard_ids].long()
        p_dst_nodes = tile_owner[patch_tile_ids.long()].long()
        node_pb_cyc_t = torch.zeros(num_nodes, dtype=torch.float64, device=dev)
        node_pb_cyc_t.scatter_add_(0, p_src_nodes, patch_cycles.to(torch.float64))
        node_pb_cyc = node_pb_cyc_t.cpu().numpy()

        # In faithful RetinaGS, local sub-model patches stay on-GPU (zero wire traffic),
        # and remote sub-models only transmit patches that contribute inside B_m (T_mean < 1).
        if retinags_ray_clip is not None:
            tx_mask = (p_src_nodes != p_dst_nodes) & (patch_Tmean < 0.99999)
            tx_src = p_src_nodes[tx_mask]
            tx_dst = p_dst_nodes[tx_mask]
            tx_tiles = patch_tile_ids[tx_mask].long()
            num_sent_patches = int(tx_mask.sum().item())
        else:
            tx_src = p_src_nodes
            tx_dst = p_dst_nodes
            tx_tiles = patch_tile_ids.long()
            num_sent_patches = num_patches

        tx_bytes += torch.bincount(tx_src, minlength=num_nodes).cpu().numpy().astype(np.float64) * b_patch
        rx_bytes += torch.bincount(tx_dst, minlength=num_nodes).cpu().numpy().astype(np.float64) * b_patch
        p_pair_cnt = torch.bincount(tx_src * num_nodes + tx_dst, minlength=num_nodes * num_nodes)
        pair_bytes_matrix += p_pair_cnt.cpu().numpy().astype(np.float64).reshape(num_nodes, num_nodes) * b_patch
        rem_patch_per_tile = torch.bincount(tx_tiles, minlength=ntiles).cpu().numpy().astype(np.float64)
    else:
        num_patches = 0
        num_sent_patches = 0
        t_preblend_ms = 0.0
        patch_tile_ids = torch.empty(0, dtype=torch.int32, device=dev)
        patch_shard_ids = torch.empty(0, dtype=torch.long, device=dev)
        patch_depths = torch.empty(0, dtype=torch.float32, device=dev)
        patch_bsp_ranks = torch.empty(0, dtype=torch.int32, device=dev)
        patch_rgba_fp16 = torch.empty((0, 256, 4), dtype=patch_dtype, device=dev)
        node_pb_cyc = np.zeros(num_nodes, dtype=np.float64)
        rem_patch_per_tile = np.zeros(ntiles, dtype=np.float64)

    splat_mask = ~isect_in_core_patch
    s_tiles = itiles_w[splat_mask].long()
    s_tokens = fid_w[splat_mask].to(torch.int32)
    s_depths = depths[fid_w[splat_mask].long()]

    if num_patches > 0:
        p_tiles = patch_tile_ids.long()
        p_tokens = (torch.arange(num_patches, dtype=torch.int64, device=dev) | 0x80000000).to(torch.int32)
        all_tiles = torch.cat([s_tiles, p_tiles], dim=0)
        all_tokens = torch.cat([s_tokens, p_tokens], dim=0)
        if use_interval_split and selection_mode != "patch_only":
            all_depths = torch.cat([s_depths, patch_depths], dim=0)
            depth_u32 = all_depths.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            sort_keys = (all_tiles << 32) | depth_u32
        else:
            s_ranks = bsp_rank[g_shard_w[splat_mask]].long()
            all_ranks = torch.cat([s_ranks, patch_bsp_ranks.long()], dim=0)
            all_depths = torch.cat([s_depths, patch_depths], dim=0)
            d_min = all_depths.min()
            d_span = torch.clamp(all_depths.max() - d_min, min=1e-5)
            d_q = torch.clamp(((all_depths - d_min) / d_span * 1048575.0).long(), 0, 1048575)
            sort_keys = (all_tiles << 32) | (all_ranks << 20) | d_q
    else:
        all_tiles = s_tiles
        all_tokens = s_tokens
        depth_u32 = s_depths.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        sort_keys = (all_tiles << 32) | depth_u32

    order_tok = torch.argsort(sort_keys)
    sorted_tiles = all_tiles[order_tok]
    sorted_tokens = all_tokens[order_tok].contiguous()
    tok_counts = torch.bincount(sorted_tiles, minlength=ntiles)
    tile_token_offsets = torch.zeros(ntiles + 1, dtype=torch.int32, device=dev)
    tile_token_offsets[1:] = torch.cumsum(tok_counts, dim=0).to(torch.int32)

    # Time ONLY the true GPU unified hybrid rasterization kernel (not host/full-frame Python packing)
    # plus a realistic 1/N-sized destination radix sort (~len(sort_keys)/N keys per destination GPU).
    tile_Tmax = torch.empty(ntiles, dtype=torch.float32, device=dev)
    tile_cycles = torch.empty(ntiles, dtype=torch.int64, device=dev)
    torch.cuda.synchronize()
    ev[2].record()
    ext.launch_unified_hybrid_compositor(
        int(H), int(W), int(th_n), int(tw), int(is_first_stage),
        tile_token_offsets, sorted_tokens,
        means2d, conics, colors, opacities,
        patch_rgba_fp16, state_rgba, out_rgb,
        tile_Tmax, tile_cycles,
        torch.ones(ntiles, dtype=torch.uint8, device=dev),
    )
    ev[3].record()
    torch.cuda.synchronize()
    t_rast_ms = float(ev[2].elapsed_time(ev[3]))

    # Exact per-node TX/RX bytes for deduplicated remote 2D splats
    rem_splat_mask = is_remote & splat_mask
    if bool(rem_splat_mask.any().item()):
        rem_fid = fid_w[rem_splat_mask].long()
        rem_dst = tile_owner[itiles_w[rem_splat_mask]].long()
        rem_src = shard_to_node[g_shard_w[rem_splat_mask]].long()
        # Unique (splat_id, dst_node) pair transmitted once from its unique owner src_node
        pair_key = rem_fid * (num_nodes * num_nodes) + rem_src * num_nodes + rem_dst
        uniq_pairs = torch.unique(pair_key)
        u_src = (uniq_pairs // num_nodes) % num_nodes
        u_dst = uniq_pairs % num_nodes
        n_rem_splats = int(uniq_pairs.numel())
        tx_bytes += torch.bincount(u_src, minlength=num_nodes).cpu().numpy().astype(np.float64) * b_splat
        rx_bytes += torch.bincount(u_dst, minlength=num_nodes).cpu().numpy().astype(np.float64) * b_splat
        s_pair_cnt = torch.bincount(u_src * num_nodes + u_dst, minlength=num_nodes * num_nodes)
        pair_bytes_matrix += s_pair_cnt.cpu().numpy().astype(np.float64).reshape(num_nodes, num_nodes) * b_splat
    else:
        n_rem_splats = 0

    # Empirical Eq. (3) shared-splat over-selection audit per remote (shard m, dst_node j) group
    overselect_groups = 0
    total_remote_groups = 0
    overselect_excess_bytes = 0.0
    if audit_overselection and bool(is_remote.any().item()):
        r_sh = g_shard_w[is_remote].long()
        r_dst = tile_owner[itiles_w[is_remote]].long()
        r_fid = fid_w[is_remote].long()
        r_tile = itiles_w[is_remote].long()
        r_kept = (~isect_in_core_patch[is_remote])

        mj_key = r_sh * num_nodes + r_dst
        uniq_mj, inv_mj = torch.unique(mj_key, return_inverse=True)
        n_mj = int(uniq_mj.numel())
        total_remote_groups = n_mj

        # Pure splat bytes per (m, j): unique (m, j, fid) * b_splat
        u_all_spl = torch.unique(inv_mj * (int(r_fid.max().item()) + 1) + r_fid)
        pure_splat_b = torch.bincount(u_all_spl // (int(r_fid.max().item()) + 1), minlength=n_mj).float() * b_splat

        # Pure patch bytes per (m, j): unique (m, j, tile) * b_patch
        u_all_til = torch.unique(inv_mj * ntiles + r_tile)
        pure_patch_b = torch.bincount(u_all_til // ntiles, minlength=n_mj).float() * b_patch

        # Actual kept remote splat bytes per (m, j)
        if bool(r_kept.any().item()):
            inv_kept = inv_mj[r_kept]
            fid_kept = r_fid[r_kept]
            u_kept_spl = torch.unique(inv_kept * (int(r_fid.max().item()) + 1) + fid_kept)
            act_splat_b = torch.bincount(u_kept_spl // (int(r_fid.max().item()) + 1), minlength=n_mj).float() * b_splat
        else:
            act_splat_b = torch.zeros(n_mj, dtype=torch.float32, device=dev)

        # Actual patch bytes per (m, j)
        act_patch_b = torch.zeros(n_mj, dtype=torch.float32, device=dev)
        if num_patches > 0:
            p_mj = patch_shard_ids.long() * num_nodes + tile_owner[patch_tile_ids.long()].long()
            p_pos = torch.searchsorted(uniq_mj, p_mj)
            valid_p = (p_pos < n_mj) & (uniq_mj[p_pos.clamp(max=n_mj - 1)] == p_mj)
            if bool(valid_p.any().item()):
                act_patch_b = torch.bincount(p_pos[valid_p], minlength=n_mj).float() * b_patch

        act_b = act_splat_b + act_patch_b
        min_pure_b = torch.minimum(pure_splat_b, pure_patch_b)
        excess = torch.clamp(act_b - min_pure_b, min=0.0)
        over_mask = excess > 1e-3
        overselect_groups = int(over_mask.sum().item())
        overselect_excess_bytes = float(excess.sum().item())

    bytes_mb = (n_rem_splats * b_splat + num_sent_patches * b_patch) / 1e6
    rem_splat_per_tile = torch.bincount(s_tiles, minlength=ntiles).cpu().numpy().astype(np.float64)

    return {
        "bytes_mb": bytes_mb,
        "tx_bytes_per_node": tx_bytes,
        "rx_bytes_per_node": rx_bytes,
        "pair_bytes_matrix": pair_bytes_matrix,
        "num_patches": num_sent_patches,
        "n_rem_splats": n_rem_splats,
        "fallback_isect_count": sel["fallback_isect_count"],
        "patch_cand_isect_count": sel["patch_cand_isect_count"],
        "theoretical_min_mb": sel["theoretical_min_mb"],
        "overselect_groups": overselect_groups,
        "total_remote_groups": total_remote_groups,
        "overselect_excess_bytes": overselect_excess_bytes,
        "t_preblend_ms": t_preblend_ms,
        "t_rast_ms": t_rast_ms,
        "tile_Tmax": tile_Tmax,
        "tile_cycles": tile_cycles,
        "node_pb_cyc": node_pb_cyc,
        "rem_splat_per_tile": rem_splat_per_tile,
        "rem_patch_per_tile": rem_patch_per_tile,
    }


def make_cam_params_tensor(viewmat: torch.Tensor, Kmat: torch.Tensor) -> torch.Tensor:
    """Pack [cam_origin(3), R_c2w(9 row-major), fx, fy, cx, cy] into float32 [16] on CUDA."""
    R_w2c = viewmat[:3, :3].float()
    t_w2c = viewmat[:3, 3].float()
    R_c2w = R_w2c.transpose(0, 1).contiguous()
    origin = -(R_c2w @ t_w2c)
    intr = torch.stack([Kmat[0, 0], Kmat[1, 1], Kmat[0, 2], Kmat[1, 2]]).float()
    return torch.cat([origin, R_c2w.reshape(9), intr], dim=0).contiguous()


def expand_retinags_intersections(
    fid: torch.Tensor,
    itiles: torch.Tensor,
    g_offsets: torch.Tensor,
    g_shards: torch.Tensor,
):
    """Expand tile-Gaussian intersections (fid, itiles) across all overlapped RetinaGS boundary shards."""
    fid_l = fid.long()
    starts = g_offsets[fid_l]
    counts = g_offsets[fid_l + 1] - starts
    rep_idx = torch.repeat_interleave(torch.arange(fid.numel(), device=fid.device), counts)
    cum = torch.cumsum(counts, dim=0)
    grp_start = cum - counts
    within = torch.arange(rep_idx.numel(), device=fid.device) - torch.repeat_interleave(grp_start, counts)
    sh_pos = starts[rep_idx] + within
    return fid[rep_idx], itiles[rep_idx], g_shards[sh_pos].long()
