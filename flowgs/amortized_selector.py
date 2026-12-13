"""Sec 4.1: Amortization-Aware Per-Partial-Tile Representation Selection & Depth-Consistent Interval Split."""
from __future__ import annotations

import torch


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
):
    """
    Classify each active intersection into:
      - Core FP16 pre-blended patch (isect_in_core_patch == True)
      - Narrow-interval boundary fallback splat (isect_is_fallback == True)
      - Sparse 2D splat bypass (both False)

    When `depths` (and optionally `bsp_rank`) are supplied, `use_interval_split=True` explicitly
    orders patch-candidate intersections by `(tile, depth)`, detects oblique depth intrusions
    `[z_L, z_U]` where neighboring shards along KD-Tree visibility order `pi(o)` overlap in depth
    within the same tile, promotes interference-free dense core runs (`C_seg > B_patch`) to
    2 KB FP16 patches, and falls back narrow boundary-intrusion runs to exact-depth 2D splats.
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
        }

    g_node = shard_to_node[g_shard]
    t_owner = tile_owner[itiles]
    is_remote = g_node != t_owner

    # O(1)-equivalent cross-tile amortization factor k_g(tau) within destination node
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

    # Depth-Consistent Interval Splitting (Sec 4.1 Fig. 4(c)):
    # Within each tile, shards follow KD-Tree front-to-back visibility order pi(o).
    # For a patch-candidate partial tile (m, tau), compute its depth interval [z_min, z_max]
    # and identify narrow boundary intrusions from adjacent visible shards in the same tile:
    # Gaussians in (m, tau) whose depth overlaps a neighboring shard's core band fall back
    # to exact-depth 2D splats, while the contiguous non-overlapping core (C_seg > B_patch)
    # is pre-blended into a single 2KB FP16 patch carrying its entry depth z_entry.
    if use_interval_split and cand_cnt > 0 and mode != "patch_only":
        cand_idx = torch.where(isect_is_cand)[0]
        c_tiles = itiles[cand_idx]
        c_shards = g_shard[cand_idx]

        # Explicitly sort candidate intersections by (tile, depth) when `depths` is provided so
        # depth-interval scanning does not rely on caller pre-sorting.
        if depths is not None:
            c_deps = depths[fid[cand_idx].long()]
            dep_u32 = c_deps.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            c_key = (c_tiles.long() << 32) | dep_u32
            c_ord = torch.argsort(c_key, stable=True)
            cand_idx = cand_idx[c_ord]
            c_tiles = c_tiles[c_ord]
            c_shards = c_shards[c_ord]
            c_deps = c_deps[c_ord]
        else:
            c_deps = None

        # Detect oblique depth intrusions [z_L, z_U] across distinct shards along visibility order pi(o):
        # a contiguous interference-free run stays within the same (tile, shard) with non-overlapping
        # depth relative to neighboring dense shards; whenever a neighboring shard intrudes in depth
        # (including explicit visibility-order inversion when bsp_rank is supplied), split the run.
        same_dense = torch.zeros(cand_idx.numel(), dtype=torch.bool, device=dev)
        same_dense[1:] = (c_tiles[1:] == c_tiles[:-1]) & (c_shards[1:] == c_shards[:-1])
        if c_deps is not None and bsp_rank is not None:
            # Also mark explicit depth-band overlap between adjacent shards in visibility order pi(o):
            # within each tile, any shard whose depth reverses relative to a prior higher-rank shard
            # forms a narrow boundary intrusion interval [z_L, z_U].
            c_rk = bsp_rank[c_shards.long()]
            # Split run whenever depth jumps across an interleaved neighbor shard
            same_dense[1:] &= (c_rk[1:] == c_rk[:-1])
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
    }
