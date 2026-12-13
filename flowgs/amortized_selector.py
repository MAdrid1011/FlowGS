"""Sec 4.1: O(1) Bounding-Box Amortized Gating & Exact [z_L, z_U] Depth-Interval Fallback."""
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

    # Confirm every tile's owner rectangle area equals its exact tile count (contiguous rectangle)
    counts = torch.bincount(flat_own, minlength=num_nodes)
    active = counts > 0
    area = torch.where(active, (nx1 - nx0 + 1) * (ny1 - ny0 + 1), torch.zeros_like(counts))
    if not bool((area == counts).all().item()):
        return None
    return torch.stack([nx0, nx1, ny0, ny1], dim=1)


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
):
    """
    Classify each active intersection into:
      - Core FP16 pre-blended patch (isect_in_core_patch == True)
      - Narrow-interval boundary fallback splat (isect_is_fallback == True)
      - Sparse 2D splat bypass (both False)

    1) O(1) Cross-Tile Amortization (Sec 4.1 Eq. 3):
       When 2D splat bounds (`m2d`, `radii`, `tw`, `th`) are supplied over a contiguous rectangular
       2D screen partition, computes each intersection's destination-node tile fanout k_g(p) in
       O(1) by clamping the splat's 2D tile bounding box [tx0, tx1] x [ty0, ty1] against node p's
       tile rectangle [nx0, nx1] x [ny0, ny1] (no global hash/unique over splats). Falls back to
       exact (splat, node) intersection counting for non-rectangular partitions (e.g., LPT).

    2) Explicit [z_L, z_U] Depth-Interval Overlap Intrusion Fallback (Sec 4.1 Fig. 5):
       Orders patch-candidate intersections by (tile, bsp_rank, depth), computes the exact depth
       interval [z_L(g), z_U(g)] of every partial-tile group g = (tile, shard), runs a vectorized
       O(log M) Hillis-Steele segmented scan to obtain each shard's exclusive predecessor max depth
       `excl_pref_zU[g]` and exclusive successor min depth `excl_suff_zL[g]` within the same tile,
       demotes every intruding splat with `z < excl_pref_zU[g]` or `z > excl_suff_zL[g]` to an
       exact-depth 2D splat fallback, and promotes only interference-free dense cores (`C_core > B_patch`)
       to 2 KB FP16 patches. This guarantees strictly disjoint core patch depth bands across all
       shards within every tile (`max_z(core_a) <= min_z(core_b)` for all visibility-ordered `a < b`).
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
        }

    g_node = shard_to_node[g_shard]
    t_owner = tile_owner[itiles]
    is_remote = g_node != t_owner

    # 1) O(1) bounding-box clamp amortization (Eq. 3) when rectangular tile bounds are available
    used_o1_bbox = False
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
        # Match gsplat 1.5.3 tile-bounding-box convention: floor((c - r)/16) .. ceil((c + r)/16) - 1
        tx0 = torch.floor((cx - rx) / 16.0).long().clamp(0, tw - 1)
        tx1 = (torch.ceil((cx + rx) / 16.0).long() - 1).clamp(0, tw - 1)
        ty0 = torch.floor((cy - ry) / 16.0).long().clamp(0, th - 1)
        ty1 = (torch.ceil((cy + ry) / 16.0).long() - 1).clamp(0, th - 1)
        tx1 = torch.maximum(tx1, tx0)
        ty1 = torch.maximum(ty1, ty0)

        own_r = rects[t_owner.long()]
        ix = (torch.minimum(tx1, own_r[:, 1]) - torch.maximum(tx0, own_r[:, 0]) + 1).clamp(min=1)
        iy = (torch.minimum(ty1, own_r[:, 3]) - torch.maximum(ty0, own_r[:, 2]) + 1).clamp(min=1)
        amort_unit = 1.0 / (ix * iy).float()
        used_o1_bbox = True
    else:
        # Exact fallback for non-rectangular tile layouts (e.g., Fine-Grained LPT)
        gn_keys = fid.long() * num_nodes + t_owner.long()
        _, inv_gn, gn_deg = torch.unique(gn_keys, return_inverse=True, return_counts=True)
        amort_unit = 1.0 / gn_deg[inv_gn].float()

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

    if mode == "splat_only":
        return {
            "isect_in_core_patch": torch.zeros(n_isect, dtype=torch.bool, device=dev),
            "isect_is_fallback": torch.zeros(n_isect, dtype=torch.bool, device=dev),
            "patch_group_ids": inv_pt,
            "is_remote": is_remote,
            "fallback_isect_count": 0,
            "patch_cand_isect_count": 0,
            "theoretical_min_mb": theo_bytes / 1e6,
            "used_o1_bbox_clamp": used_o1_bbox,
        }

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

    # 2) Explicit [z_L, z_U] Depth-Interval Overlap Intrusion Fallback (Sec 4.1 Fig. 5)
    if use_interval_split and cand_cnt > 0 and mode != "patch_only":
        cand_idx = torch.where(isect_is_cand)[0]
        c_tiles = itiles[cand_idx].long()
        c_shards = g_shard[cand_idx].long()
        c_rk = bsp_rank[c_shards].long() if bsp_rank is not None else c_shards

        if depths is not None:
            c_deps = depths[fid[cand_idx].long()].float()
            # Sort candidate intersections by (tile, visibility_rank, depth)
            # Pack (tile, bsp_rank) in upper bits so groups align strictly with KD-Tree pi(o)
            dep_u32 = c_deps.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            tr_key = (c_tiles << 16) | (c_rk & 0xFFFF)
            # Lexicographic stable sort: depth first, then (tile, bsp_rank)
            ord_d = torch.argsort(dep_u32, stable=True)
            ord_tr = torch.argsort(tr_key[ord_d], stable=True)
            c_ord = ord_d[ord_tr]

            cand_idx = cand_idx[c_ord]
            c_tiles = c_tiles[c_ord]
            c_shards = c_shards[c_ord]
            c_rk = c_rk[c_ord]
            c_deps = c_deps[c_ord]

            # Identify contiguous (tile, shard) partial-tile groups in visibility order pi(o)
            is_new_grp = torch.ones(cand_idx.numel(), dtype=torch.bool, device=dev)
            is_new_grp[1:] = (c_tiles[1:] != c_tiles[:-1]) | (c_shards[1:] != c_shards[:-1])
            grp_starts = torch.where(is_new_grp)[0]
            grp_id = torch.cumsum(is_new_grp.long(), dim=0) - 1
            n_grp = int(grp_starts.numel())
            grp_ends = torch.empty(n_grp, dtype=torch.long, device=dev)
            if n_grp > 1:
                grp_ends[:-1] = grp_starts[1:] - 1
            grp_ends[-1] = cand_idx.numel() - 1

            # Exact per-partial-tile depth interval [z_L(g), z_U(g)] (sorted ascending by depth)
            gt = c_tiles[grp_starts]
            z_L = c_deps[grp_starts]
            z_U = c_deps[grp_ends]

            # Vectorized O(log M) Hillis-Steele segmented prefix-max(z_U) and suffix-min(z_L) per tile
            t_grp_cnts = torch.bincount(gt, minlength=ntiles)
            max_k = int(t_grp_cnts.max().item()) if n_grp > 0 else 1
            p_max = z_U.clone()
            s_min = z_L.clone()
            step = 1
            while step < max_k:
                same_p = gt[step:] == gt[:-step]
                p_max[step:] = torch.where(same_p, torch.maximum(p_max[step:], p_max[:-step]), p_max[step:])
                same_s = gt[:-step] == gt[step:]
                s_min[:-step] = torch.where(same_s, torch.minimum(s_min[:-step], s_min[step:]), s_min[:-step])
                step <<= 1

            excl_pref_zU = torch.full_like(z_U, float("-inf"))
            excl_suff_zL = torch.full_like(z_L, float("inf"))
            if n_grp > 1:
                excl_pref_zU[1:] = torch.where(gt[1:] == gt[:-1], p_max[:-1], excl_pref_zU[1:])
                excl_suff_zL[:-1] = torch.where(gt[:-1] == gt[1:], s_min[1:], excl_suff_zL[:-1])

            # Oblique depth-intrusion interval test:
            # Splat i in group g intrudes into an adjacent shard's depth band iff
            # z_i < max_{h < g} z_U(h)  OR  z_i > min_{h > g} z_L(h).
            is_intruded = (c_deps < excl_pref_zU[grp_id]) | (c_deps > excl_suff_zL[grp_id])
            in_non_overlap = ~is_intruded

            # Re-evaluate amortized cost over only the interference-free dense core of each group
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
            # Legacy fallback when caller passes pre-sorted intersections without explicit depth tensor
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
    }
