"""Sec 4.1: O(1) Bounding-Box Amortized Gating & Cross-Rank [z_L, z_U] Depth-Interval Fallback."""
from __future__ import annotations

import torch


def extract_rectangular_node_bounds(
    tile_owner: torch.Tensor, tw: int, th: int, num_nodes: int
) -> torch.Tensor | None:
    """
    Verify whether `tile_owner` (length tw*th) assigns each node a single contiguous 2D tile
    rectangle [nx0, nx1] x [ny0, ny1]. Returns an int64 tensor of shape [num_nodes, 4]
    (nx0, nx1, ny0, ny1) if rectangular (FlowGS, Grendel-GS, RetinaGS), else None (e.g., LPT).
    """
    if tile_owner.numel() != tw * th:
        return None
    dev = tile_owner.device
    grid = tile_owner.reshape(th, tw).long()
    ys = torch.arange(th, device=dev, dtype=torch.long).unsqueeze(1).expand(th, tw)
    xs = torch.arange(tw, device=dev, dtype=torch.long).unsqueeze(0).expand(th, tw)
    flat_own = grid.reshape(-1)
    flat_x = xs.reshape(-1)
    flat_y = ys.reshape(-1)

    nx0 = torch.full((num_nodes,), tw, dtype=torch.long, device=dev)
    nx1 = torch.full((num_nodes,), -1, dtype=torch.long, device=dev)
    ny0 = torch.full((num_nodes,), th, dtype=torch.long, device=dev)
    ny1 = torch.full((num_nodes,), -1, dtype=torch.long, device=dev)

    nx0.scatter_reduce_(0, flat_own, flat_x, reduce="amin", include_self=True)
    nx1.scatter_reduce_(0, flat_own, flat_x, reduce="amax", include_self=True)
    ny0.scatter_reduce_(0, flat_own, flat_y, reduce="amin", include_self=True)
    ny1.scatter_reduce_(0, flat_own, flat_y, reduce="amax", include_self=True)

    counts = torch.bincount(flat_own, minlength=num_nodes)
    active = counts > 0
    area = torch.where(active, (nx1 - nx0 + 1) * (ny1 - ny0 + 1), torch.zeros_like(counts))
    if not bool((area == counts).all().item()):
        return None
    return torch.stack([nx0, nx1, ny0, ny1], dim=1)


def _compute_amort_unit(
    fid: torch.Tensor,
    t_owner: torch.Tensor,
    tile_owner: torch.Tensor,
    num_nodes: int,
    m2d: torch.Tensor | None = None,
    radii: torch.Tensor | None = None,
    tw: int | None = None,
    th: int | None = None,
    node_tile_rects: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """O(1) bounding-box clamp amortization for rectangular 2D partitions; exact fallback for LPT."""
    rects = node_tile_rects
    if rects is None and m2d is not None and radii is not None and tw is not None and th is not None:
        rects = extract_rectangular_node_bounds(tile_owner, tw, th, num_nodes)

    if rects is not None and m2d is not None and radii is not None and tw is not None and th is not None:
        fid_l = fid.long()
        cx = m2d[fid_l, 0]
        cy = m2d[fid_l, 1]
        if radii.ndim == 2 and radii.shape[1] >= 2:
            rx = radii[fid_l, 0].float()
            ry = radii[fid_l, 1].float()
        else:
            r1 = radii[fid_l].float()
            rx, ry = r1, r1
        tx0 = torch.floor((cx - rx) / 16.0).long().clamp(0, tw - 1)
        tx1 = (torch.ceil((cx + rx) / 16.0).long() - 1).clamp(0, tw - 1)
        ty0 = torch.floor((cy - ry) / 16.0).long().clamp(0, th - 1)
        ty1 = (torch.ceil((cy + ry) / 16.0).long() - 1).clamp(0, th - 1)
        tx1 = torch.maximum(tx1, tx0)
        ty1 = torch.maximum(ty1, ty0)

        own_r = rects[t_owner.long()]
        ix = (torch.minimum(tx1, own_r[:, 1]) - torch.maximum(tx0, own_r[:, 0]) + 1).clamp(min=1)
        iy = (torch.minimum(ty1, own_r[:, 3]) - torch.maximum(ty0, own_r[:, 2]) + 1).clamp(min=1)
        return 1.0 / (ix * iy).float(), True

    gn_keys = fid.long() * num_nodes + t_owner.long()
    _, inv_gn, gn_deg = torch.unique(gn_keys, return_inverse=True, return_counts=True)
    return 1.0 / gn_deg[inv_gn].float(), False


def extract_candidate_depth_intervals(
    fid: torch.Tensor,
    itiles: torch.Tensor,
    g_shard: torch.Tensor,
    shard_to_node: torch.Tensor,
    tile_owner: torch.Tensor,
    depths: torch.Tensor,
    ntiles: int,
    num_nodes: int = 16,
    b_splat: float = 48.0,
    b_patch: float = 2048.0,
    mode: str = "amortized",
    m2d: torch.Tensor | None = None,
    radii: torch.Tensor | None = None,
    tw: int | None = None,
    th: int | None = None,
    node_tile_rects: torch.Tensor | None = None,
    strict_all_shards: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Extract this rank's compact sparse candidate partial-tile depth intervals
    `(gt[int32], gsh[int32], z_L[float32], z_U[float32])` (16 B per candidate partial tile)
    for lightweight cross-rank interval synchronization prior to `[z_L, z_U]` fallback splitting.

    When `strict_all_shards=True`, exports all active partial-tile intervals `(m, tau)` on this rank
    (both candidate patches and sparse/local shards) so the tile owner's exclusive prefix-max /
    suffix-min scan prevents any sparse shard from intruding into a pre-blended core patch.
    """
    dev = fid.device
    if fid.numel() == 0 or mode in ("splat_only", "patch_only"):
        return (
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty(0, dtype=torch.float32, device=dev),
            torch.empty(0, dtype=torch.float32, device=dev),
        )

    t_owner = tile_owner[itiles]
    amort_unit, _ = _compute_amort_unit(
        fid, t_owner, tile_owner, num_nodes, m2d=m2d, radii=radii, tw=tw, th=th, node_tile_rects=node_tile_rects
    )
    pt_keys = g_shard.long() * ntiles + itiles.long()
    uniq_pt, inv_pt = torch.unique(pt_keys, return_inverse=True)
    n_pt = uniq_pt.numel()
    amort_per_pt = torch.zeros(n_pt, dtype=torch.float32, device=dev)
    amort_per_pt.scatter_add_(0, inv_pt, amort_unit)
    raw_per_pt = torch.bincount(inv_pt, minlength=n_pt).float()

    pt_shard = uniq_pt // ntiles
    pt_tile = uniq_pt % ntiles
    pt_is_remote = shard_to_node[pt_shard] != tile_owner[pt_tile]
    n_star = b_patch / b_splat
    pt_is_patch = pt_is_remote & ((raw_per_pt > n_star) if mode == "raw_count" else (amort_per_pt > n_star))

    cand_pt_ids = torch.arange(n_pt, device=dev) if strict_all_shards else torch.where(pt_is_patch)[0]
    if cand_pt_ids.numel() == 0:
        return (
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty(0, dtype=torch.int32, device=dev),
            torch.empty(0, dtype=torch.float32, device=dev),
            torch.empty(0, dtype=torch.float32, device=dev),
        )

    z_all = depths[fid.long()].float()
    zL_all = torch.full((n_pt,), float("inf"), dtype=torch.float32, device=dev)
    zU_all = torch.full((n_pt,), float("-inf"), dtype=torch.float32, device=dev)
    zL_all.scatter_reduce_(0, inv_pt, z_all, reduce="amin", include_self=True)
    zU_all.scatter_reduce_(0, inv_pt, z_all, reduce="amax", include_self=True)
    return (
        pt_tile[cand_pt_ids].to(torch.int32),
        pt_shard[cand_pt_ids].to(torch.int32),
        zL_all[cand_pt_ids],
        zU_all[cand_pt_ids],
    )


def compute_global_excl_bounds(
    gt: torch.Tensor,
    gsh: torch.Tensor,
    z_L: torch.Tensor,
    z_U: torch.Tensor,
    bsp_rank: torch.Tensor | None,
    ntiles: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sort all candidate `(tile, shard, z_L, z_U)` intervals globally by `(tile, bsp_rank)` and run
    a vectorized O(log M) Hillis-Steele segmented scan to obtain each `(tile, shard)` entry's
    exclusive predecessor max depth `excl_pref_zU` and exclusive successor min depth `excl_suff_zL`.
    """
    dev = gt.device
    gt_l = gt.long()
    gsh_l = gsh.long()
    rk = bsp_rank[gsh_l].long() if bsp_rank is not None else gsh_l
    tr_key = (gt_l << 16) | (rk & 0xFFFF)
    ord_g = torch.argsort(tr_key, stable=True)
    gt_s = gt_l[ord_g]
    gsh_s = gsh_l[ord_g]
    zL_s = z_L[ord_g].float()
    zU_s = z_U[ord_g].float()
    n_grp = int(gt_s.numel())

    t_grp_cnts = torch.bincount(gt_s, minlength=ntiles)
    max_k = int(t_grp_cnts.max().item()) if n_grp > 0 else 1
    p_max = zU_s.clone()
    s_min = zL_s.clone()
    step = 1
    while step < max_k:
        same_p = gt_s[step:] == gt_s[:-step]
        p_max[step:] = torch.where(same_p, torch.maximum(p_max[step:], p_max[:-step]), p_max[step:])
        same_s = gt_s[:-step] == gt_s[step:]
        s_min[:-step] = torch.where(same_s, torch.minimum(s_min[:-step], s_min[step:]), s_min[:-step])
        step <<= 1

    excl_pref_zU = torch.full_like(zU_s, float("-inf"))
    excl_suff_zL = torch.full_like(zL_s, float("inf"))
    if n_grp > 1:
        excl_pref_zU[1:] = torch.where(gt_s[1:] == gt_s[:-1], p_max[:-1], excl_pref_zU[1:])
        excl_suff_zL[:-1] = torch.where(gt_s[:-1] == gt_s[1:], s_min[1:], excl_suff_zL[:-1])
    keys_sorted = gt_s * 65536 + gsh_s
    # Sort keys_sorted for O(log G) searchsorted lookup from local groups
    k_ord = torch.argsort(keys_sorted)
    return keys_sorted[k_ord], excl_pref_zU[k_ord], excl_suff_zL[k_ord], gsh_s[k_ord]


def select_hybrid_representation(
    fid: torch.Tensor,
    itiles: torch.Tensor,
    g_shard: torch.Tensor,
    shard_to_node: torch.Tensor,
    tile_owner: torch.Tensor,
    ntiles: int,
    num_nodes: int = 16,
    b_splat: float = 48.0,
    b_patch: float = 2048.0,
    mode: str = "amortized",
    use_interval_split: bool = True,
    patch_include_local: bool = False,
    depths: torch.Tensor | None = None,
    bsp_rank: torch.Tensor | None = None,
    m2d: torch.Tensor | None = None,
    radii: torch.Tensor | None = None,
    tw: int | None = None,
    th: int | None = None,
    node_tile_rects: torch.Tensor | None = None,
    global_intervals: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    precomputed_excl_bounds: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    audit_overselection: bool = False,
    audit_tile_owner: torch.Tensor | None = None,
    strict_all_shards: bool = False,
):
    """
    Classify each active intersection into:
      - Core FP16 pre-blended patch (`isect_in_core_patch == True`)
      - Narrow-interval boundary fallback splat (`isect_is_fallback == True`)
      - Sparse 2D splat bypass (both False)

    Supports cross-rank `[z_L, z_U]` depth-interval intrusion detection via `global_intervals`
    `(all_gt, all_gsh, all_zL, all_zU)` gathered across all N ranks, guaranteeing strictly
    disjoint dense core patches even when overlapping shards reside on distinct source nodes.
    """
    dev = fid.device
    n_isect = fid.numel()
    if n_isect == 0:
        empty_b = torch.empty(0, dtype=torch.bool, device=dev)
        empty_l = torch.empty(0, dtype=torch.long, device=dev)
        return {
            "isect_in_core_patch": empty_b,
            "isect_is_fallback": empty_b,
            "patch_group_ids": empty_l,
            "is_remote": empty_b,
            "fallback_isect_count": 0,
            "patch_cand_isect_count": 0,
            "theoretical_min_mb": 0.0,
            "used_o1_bbox_clamp": False,
            "overselect_groups": 0,
            "total_remote_groups": 0,
            "overselect_excess_bytes": 0.0,
        }

    g_node = shard_to_node[g_shard]
    t_owner = tile_owner[itiles]
    is_remote = g_node != t_owner

    # Pure-splat fast path (Grendel-GS, Count-2D, LPT): zero amortization, grouping, or lower-bound overhead
    if mode == "splat_only":
        return {
            "isect_in_core_patch": torch.zeros(n_isect, dtype=torch.bool, device=dev),
            "isect_is_fallback": torch.zeros(n_isect, dtype=torch.bool, device=dev),
            "patch_group_ids": torch.empty(0, dtype=torch.long, device=dev),
            "is_remote": is_remote,
            "fallback_isect_count": 0,
            "patch_cand_isect_count": 0,
            "theoretical_min_mb": 0.0,
            "used_o1_bbox_clamp": False,
            "overselect_groups": 0,
            "total_remote_groups": 0,
            "overselect_excess_bytes": 0.0,
        }

    # 1) O(1) bounding-box clamp amortization (Eq. 3) when rectangular tile bounds are available
    amort_unit, used_o1_bbox = _compute_amort_unit(
        fid, t_owner, tile_owner, num_nodes, m2d=m2d, radii=radii, tw=tw, th=th, node_tile_rects=node_tile_rects
    )

    # Group intersections by partial tile (m, tau)
    pt_keys = g_shard.long() * ntiles + itiles.long()
    uniq_pt, inv_pt = torch.unique(pt_keys, return_inverse=True)
    n_pt = uniq_pt.numel()

    amort_per_pt = torch.zeros(n_pt, dtype=torch.float32, device=dev)
    amort_per_pt.scatter_add_(0, inv_pt, amort_unit)
    raw_per_pt = torch.bincount(inv_pt, minlength=n_pt).float()

    pt_shard = uniq_pt // ntiles
    pt_tile = uniq_pt % ntiles
    pt_is_remote = shard_to_node[pt_shard] != tile_owner[pt_tile]
    n_star = b_patch / b_splat

    # Theoretical per-partial-tile minimum bytes (lower bound for Fig. 9(b))
    pt_rem_amort = amort_per_pt[pt_is_remote]
    theo_bytes = float(torch.minimum(pt_rem_amort * b_splat, torch.full_like(pt_rem_amort, b_patch)).sum().item())

    if mode == "patch_only":
        pt_is_patch = torch.ones_like(pt_is_remote) if patch_include_local else pt_is_remote
    elif mode == "raw_count":
        pt_is_patch = pt_is_remote & (raw_per_pt > n_star)
    elif mode == "amortized":
        pt_is_patch = pt_is_remote & (amort_per_pt > n_star)
    else:
        raise ValueError(f"Unknown selection mode: {mode}")

    isect_is_cand = pt_is_patch[inv_pt]
    cand_cnt = int(isect_is_cand.sum().item())

    # 2) Explicit Cross-Rank [z_L, z_U] Depth-Interval Overlap Intrusion Fallback (Sec 4.1 Fig. 5)
    if use_interval_split and cand_cnt > 0 and mode != "patch_only":
        cand_idx = torch.where(isect_is_cand)[0]
        c_tiles = itiles[cand_idx].long()
        c_shards = g_shard[cand_idx].long()
        c_rk = bsp_rank[c_shards].long() if bsp_rank is not None else c_shards

        if depths is not None:
            c_deps = depths[fid[cand_idx].long()].float()
            dep_u32 = c_deps.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            tr_key = (c_tiles << 16) | (c_rk & 0xFFFF)
            ord_d = torch.argsort(dep_u32, stable=True)
            ord_tr = torch.argsort(tr_key[ord_d], stable=True)
            c_ord = ord_d[ord_tr]

            cand_idx = cand_idx[c_ord]
            c_tiles = c_tiles[c_ord]
            c_shards = c_shards[c_ord]
            c_deps = c_deps[c_ord]

            is_new_grp = torch.ones(cand_idx.numel(), dtype=torch.bool, device=dev)
            is_new_grp[1:] = (c_tiles[1:] != c_tiles[:-1]) | (c_shards[1:] != c_shards[:-1])
            grp_starts = torch.where(is_new_grp)[0]
            grp_id = torch.cumsum(is_new_grp.long(), dim=0) - 1
            n_grp = int(grp_starts.numel())
            grp_ends = torch.empty(n_grp, dtype=torch.long, device=dev)
            if n_grp > 1:
                grp_ends[:-1] = grp_starts[1:] - 1
            grp_ends[-1] = cand_idx.numel() - 1

            loc_gt = c_tiles[grp_starts]
            loc_gsh = c_shards[grp_starts]
            loc_zL = c_deps[grp_starts]
            loc_zU = c_deps[grp_ends]

            if precomputed_excl_bounds is not None and precomputed_excl_bounds[0].numel() > 0:
                k_sorted, g_pref_zU, g_suff_zL = precomputed_excl_bounds
                k_sorted = k_sorted.to(dev)
                g_pref_zU = g_pref_zU.to(dev)
                g_suff_zL = g_suff_zL.to(dev)
                loc_keys = loc_gt * 65536 + loc_gsh
                pos = torch.searchsorted(k_sorted, loc_keys).clamp(0, max(0, k_sorted.numel() - 1))
                matched = k_sorted[pos] == loc_keys
                excl_pref_zU = torch.where(matched, g_pref_zU[pos], torch.full_like(loc_zU, float("-inf")))
                excl_suff_zL = torch.where(matched, g_suff_zL[pos], torch.full_like(loc_zL, float("inf")))
            elif global_intervals is not None and global_intervals[0].numel() > 0:
                g_gt, g_gsh, g_zL, g_zU = global_intervals
                k_sorted, g_pref_zU, g_suff_zL, _ = compute_global_excl_bounds(
                    g_gt.to(dev), g_gsh.to(dev), g_zL.to(dev), g_zU.to(dev), bsp_rank, ntiles
                )
                loc_keys = loc_gt * 65536 + loc_gsh
                pos = torch.searchsorted(k_sorted, loc_keys).clamp(0, max(0, k_sorted.numel() - 1))
                matched = k_sorted[pos] == loc_keys
                excl_pref_zU = torch.where(matched, g_pref_zU[pos], torch.full_like(loc_zU, float("-inf")))
                excl_suff_zL = torch.where(matched, g_suff_zL[pos], torch.full_like(loc_zL, float("inf")))
            else:
                if strict_all_shards:
                    # Include ALL active shards (candidate + sparse + local) on tiles that have >=1 patch candidate
                    tile_has_cand = torch.zeros(ntiles, dtype=torch.bool, device=dev)
                    tile_has_cand[loc_gt] = True
                    active_pt_mask = tile_has_cand[pt_tile]
                    active_pt_ids = torch.where(active_pt_mask)[0]
                    z_all = depths[fid.long()].float()
                    zL_all = torch.full((n_pt,), float("inf"), dtype=torch.float32, device=dev)
                    zU_all = torch.full((n_pt,), float("-inf"), dtype=torch.float32, device=dev)
                    zL_all.scatter_reduce_(0, inv_pt, z_all, reduce="amin", include_self=True)
                    zU_all.scatter_reduce_(0, inv_pt, z_all, reduce="amax", include_self=True)
                    k_sorted, g_pref_zU, g_suff_zL, _ = compute_global_excl_bounds(
                        pt_tile[active_pt_ids],
                        pt_shard[active_pt_ids],
                        zL_all[active_pt_ids],
                        zU_all[active_pt_ids],
                        bsp_rank,
                        ntiles,
                    )
                else:
                    k_sorted, g_pref_zU, g_suff_zL, _ = compute_global_excl_bounds(
                        loc_gt, loc_gsh, loc_zL, loc_zU, bsp_rank, ntiles
                    )
                loc_keys = loc_gt * 65536 + loc_gsh
                pos = torch.searchsorted(k_sorted, loc_keys).clamp(0, max(0, k_sorted.numel() - 1))
                excl_pref_zU = g_pref_zU[pos]
                excl_suff_zL = g_suff_zL[pos]

            if strict_all_shards:
                is_intruded = (c_deps <= excl_pref_zU[grp_id]) | (c_deps >= excl_suff_zL[grp_id])
            else:
                is_intruded = (c_deps < excl_pref_zU[grp_id]) | (c_deps > excl_suff_zL[grp_id])
            in_non_overlap = ~is_intruded

            core_metric = torch.zeros(n_grp, dtype=torch.float32, device=dev)
            w_val = (
                torch.ones(cand_idx.numel(), dtype=torch.float32, device=dev)
                if mode == "raw_count"
                else amort_unit[cand_idx]
            )
            core_metric.scatter_add_(0, grp_id, torch.where(in_non_overlap, w_val, torch.zeros_like(w_val)))
            keep_core = in_non_overlap & (core_metric[grp_id] > n_star)

            isect_in_core_patch = torch.zeros(n_isect, dtype=torch.bool, device=dev)
            isect_in_core_patch[cand_idx] = keep_core
            patch_group_ids = torch.zeros(n_isect, dtype=torch.long, device=dev)
            patch_group_ids[cand_idx] = grp_id
        else:
            same_dense = torch.zeros(cand_idx.numel(), dtype=torch.bool, device=dev)
            same_dense[1:] = (c_tiles[1:] == c_tiles[:-1]) & (c_shards[1:] == c_shards[:-1])
            dense_run_id = torch.cumsum((~same_dense).long(), dim=0) - 1
            n_druns = int(dense_run_id[-1].item()) + 1
            drun_metric = torch.zeros(n_druns, dtype=torch.float32, device=dev)
            if mode == "raw_count":
                drun_metric.scatter_add_(0, dense_run_id, torch.ones(cand_idx.numel(), dtype=torch.float32, device=dev))
            else:
                drun_metric.scatter_add_(0, dense_run_id, amort_unit[cand_idx])
            keep_core = drun_metric[dense_run_id] > n_star

            isect_in_core_patch = torch.zeros(n_isect, dtype=torch.bool, device=dev)
            isect_in_core_patch[cand_idx] = keep_core
            patch_group_ids = torch.zeros(n_isect, dtype=torch.long, device=dev)
            patch_group_ids[cand_idx] = dense_run_id
    else:
        isect_in_core_patch = isect_is_cand
        patch_group_ids = inv_pt

    # Optional Eq. (3) over-selection audit (Sec. 6.3): compares hybrid bytes vs. min(pure-splat, pure-patch)
    # per remote (shard, destination-node) group
    overselect_groups = 0
    total_remote_groups = 0
    overselect_excess_bytes = 0.0
    if audit_overselection and audit_tile_owner is not None:
        t_owner = audit_tile_owner[itiles]
    if audit_overselection and bool((g_node != t_owner).any().item()):
        r_idx = torch.where(g_node != t_owner)[0]
        r_fid = fid[r_idx].long()
        r_sh = g_shard[r_idx].long()
        r_dst = t_owner[r_idx].long()
        r_icp = isect_in_core_patch[r_idx]
        r_pt = inv_pt[r_idx]
        sd_keys = r_sh * num_nodes + r_dst
        uniq_sd, inv_sd = torch.unique(sd_keys, return_inverse=True)
        total_remote_groups = int(uniq_sd.numel())
        # Pure splat bytes per (shard, dst): unique splats * B_splat
        _, u_f_inv = torch.unique(sd_keys * (int(fid.max().item()) + 1) + r_fid, return_inverse=True)
        # Map each unique (sd, fid) back to inv_sd
        u_f_sd = torch.empty(int(u_f_inv.max().item()) + 1, dtype=torch.long, device=dev)
        u_f_sd.scatter_(0, u_f_inv, inv_sd)
        pure_splat_b = torch.bincount(u_f_sd, minlength=total_remote_groups).float() * b_splat
        # Pure patch bytes per (shard, dst): unique partial tiles * B_patch
        _, u_p_inv = torch.unique(r_pt, return_inverse=True)
        u_p_sd = torch.empty(int(u_p_inv.max().item()) + 1, dtype=torch.long, device=dev)
        u_p_sd.scatter_(0, u_p_inv, inv_sd)
        pure_patch_b = torch.bincount(u_p_sd, minlength=total_remote_groups).float() * b_patch
        # Normal records share a bbox per destination. Each fallback is instead
        # an exact single-tile record, even for an otherwise shared Gaussian.
        hyb_b = torch.zeros(total_remote_groups, dtype=torch.float32, device=dev)
        fallback = isect_is_cand[r_idx] & ~r_icp
        hyb_b += torch.bincount(inv_sd[fallback], minlength=total_remote_groups).float() * b_splat
        ns_m = ~r_icp & ~fallback
        if bool(ns_m.any().item()):
            _, u_ns_inv = torch.unique(sd_keys[ns_m] * (int(fid.max().item()) + 1) + r_fid[ns_m], return_inverse=True)
            u_ns_sd = torch.empty(int(u_ns_inv.max().item()) + 1, dtype=torch.long, device=dev)
            u_ns_sd.scatter_(0, u_ns_inv, inv_sd[ns_m])
            hyb_b += torch.bincount(u_ns_sd, minlength=total_remote_groups).float() * b_splat
        if bool(r_icp.any().item()):
            _, u_cp_inv = torch.unique(patch_group_ids[r_idx[r_icp]], return_inverse=True)
            u_cp_sd = torch.empty(int(u_cp_inv.max().item()) + 1, dtype=torch.long, device=dev)
            u_cp_sd.scatter_(0, u_cp_inv, inv_sd[r_icp])
            hyb_b += torch.bincount(u_cp_sd, minlength=total_remote_groups).float() * b_patch
        best_pure = torch.minimum(pure_splat_b, pure_patch_b)
        excess = (hyb_b - best_pure).clamp(min=0.0)
        overselect_groups = int((excess > 1.0).sum().item())
        overselect_excess_bytes = float(excess.sum().item())

    fallback_cnt = cand_cnt - int(isect_in_core_patch.sum().item())
    isect_is_fallback = isect_is_cand & (~isect_in_core_patch)
    return {
        "isect_in_core_patch": isect_in_core_patch,
        "isect_is_fallback": isect_is_fallback,
        "patch_group_ids": patch_group_ids,
        "is_remote": is_remote,
        "fallback_isect_count": fallback_cnt,
        "patch_cand_isect_count": cand_cnt,
        "theoretical_min_mb": theo_bytes / 1e6,
        "used_o1_bbox_clamp": used_o1_bbox,
        "overselect_groups": overselect_groups,
        "total_remote_groups": total_remote_groups,
        "overselect_excess_bytes": overselect_excess_bytes,
    }
