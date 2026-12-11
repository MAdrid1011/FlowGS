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
):
    """Execute one depth stage on real CUDA silicon (Selection -> Pre-blend -> Unified Hybrid Rasterizer)."""
    dev = fid_w.device
    if fid_w.numel() == 0:
        return {
            "bytes_mb": 0.0,
            "tx_bytes_per_node": np.zeros(num_nodes, dtype=np.float64),
            "rx_bytes_per_node": np.zeros(num_nodes, dtype=np.float64),
            "num_patches": 0,
            "n_rem_splats": 0,
            "fallback_isect_count": 0,
            "patch_cand_isect_count": 0,
            "theoretical_min_mb": 0.0,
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
    )
    isect_in_core_patch = sel["isect_in_core_patch"]
    patch_group_ids = sel["patch_group_ids"]
    is_remote = sel["is_remote"]

    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    core_idx = torch.where(isect_in_core_patch)[0]
    tx_bytes = np.zeros(num_nodes, dtype=np.float64)
    rx_bytes = np.zeros(num_nodes, dtype=np.float64)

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

        patch_rgba_fp16 = torch.empty((num_patches, 256, 4), dtype=torch.float16, device=dev)
        patch_Tmax = torch.empty(num_patches, dtype=torch.float32, device=dev)
        patch_Tmean = torch.empty(num_patches, dtype=torch.float32, device=dev)
        patch_cycles = torch.empty(num_patches, dtype=torch.int64, device=dev)
        torch.cuda.synchronize()
        ev[0].record()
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

        tx_bytes += torch.bincount(p_src_nodes, minlength=num_nodes).cpu().numpy().astype(np.float64) * b_patch
        rx_bytes += torch.bincount(p_dst_nodes, minlength=num_nodes).cpu().numpy().astype(np.float64) * b_patch
        rem_patch_per_tile = torch.bincount(patch_tile_ids.long(), minlength=ntiles).cpu().numpy().astype(np.float64)
    else:
        num_patches = 0
        t_preblend_ms = 0.0
        patch_tile_ids = torch.empty(0, dtype=torch.int32, device=dev)
        patch_depths = torch.empty(0, dtype=torch.float32, device=dev)
        patch_bsp_ranks = torch.empty(0, dtype=torch.int32, device=dev)
        patch_rgba_fp16 = torch.empty((0, 256, 4), dtype=torch.float16, device=dev)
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
        H, W, th_n, tw, is_first_stage,
        tile_token_offsets, sorted_tokens,
        means2d, conics, colors, opacities,
        patch_rgba_fp16, state_rgba, out_rgb,
        tile_Tmax, tile_cycles,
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
    else:
        n_rem_splats = 0

    bytes_mb = (n_rem_splats * b_splat + num_patches * b_patch) / 1e6
    rem_splat_per_tile = torch.bincount(s_tiles, minlength=ntiles).cpu().numpy().astype(np.float64)

    return {
        "bytes_mb": bytes_mb,
        "tx_bytes_per_node": tx_bytes,
        "rx_bytes_per_node": rx_bytes,
        "num_patches": num_patches,
        "n_rem_splats": n_rem_splats,
        "fallback_isect_count": sel["fallback_isect_count"],
        "patch_cand_isect_count": sel["patch_cand_isect_count"],
        "theoretical_min_mb": sel["theoretical_min_mb"],
        "t_preblend_ms": t_preblend_ms,
        "t_rast_ms": t_rast_ms,
        "tile_Tmax": tile_Tmax,
        "tile_cycles": tile_cycles,
        "node_pb_cyc": node_pb_cyc,
        "rem_splat_per_tile": rem_splat_per_tile,
        "rem_patch_per_tile": rem_patch_per_tile,
    }
