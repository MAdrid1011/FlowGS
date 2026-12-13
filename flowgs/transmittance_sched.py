"""Sec 5.1 & 5.2: Hybrid 2D Base Partition, Transmittance Remaining-Load Predictor, and Patch-First 1-Hop Offload."""
from __future__ import annotations

import math
import numpy as np


def hybrid_2d_base_partition(weight_2d: np.ndarray, num_nodes: int = 16) -> np.ndarray:
    """Recursive 2D contiguous bisection partitioning screen tiles into `num_nodes` rectangular regions."""
    H, W = weight_2d.shape
    assert num_nodes >= 1, f"num_nodes={num_nodes} must be >= 1"
    owners = np.zeros((H, W), dtype=np.int32)
    nxt = [0]

    def rec(r0: int, r1: int, c0: int, c1: int, n_parts: int):
        if n_parts <= 1:
            owners[r0:r1, c0:c1] = nxt[0]
            nxt[0] += 1
            return
        left = n_parts // 2
        right = n_parts - left
        frac = left / float(n_parts)
        if (r1 - r0) >= (c1 - c0) and (r1 - r0) >= 2:
            rs = weight_2d[r0:r1, c0:c1].sum(axis=1)
            rc = np.cumsum(rs)
            mid = max(r0 + 1, min(r1 - 1, r0 + int(np.searchsorted(rc, rc[-1] * frac))))
            rec(r0, mid, c0, c1, left)
            rec(mid, r1, c0, c1, right)
        elif (c1 - c0) >= 2:
            cs = weight_2d[r0:r1, c0:c1].sum(axis=0)
            cc = np.cumsum(cs)
            mid = max(c0 + 1, min(c1 - 1, c0 + int(np.searchsorted(cc, cc[-1] * frac))))
            rec(r0, r1, c0, mid, left)
            rec(r0, r1, mid, c1, right)
        else:
            rec(r0, r1, c0, c1, 1)

    rec(0, H, 0, W, num_nodes)
    return owners.ravel()


def static_grid_owners(th_n: int, tw: int, num_nodes: int = 16) -> np.ndarray:
    """Uniform static 2D grid partition (e.g. 4x4 for N=16, 4x2 for N=8, 2x2 for N=4, 8x4 for N=32)."""
    nr = int(round(math.sqrt(num_nodes)))
    while num_nodes % nr != 0:
        nr -= 1
    nc = num_nodes // nr
    owners = np.zeros((th_n, tw), dtype=np.int32)
    for r in range(th_n):
        gr = min(nr - 1, (r * nr) // th_n)
        for c in range(tw):
            gc = min(nc - 1, (c * nc) // tw)
            owners[r, c] = gr * nc + gc
    return owners.ravel()


def lpt_tile_owners(tile_weights: np.ndarray, num_nodes: int = 16) -> np.ndarray:
    """Fine-grained LPT tile scattering across all N nodes (destroys 2D locality)."""
    order = np.argsort(-tile_weights)
    owners = np.zeros(len(tile_weights), dtype=np.int32)
    loads = np.zeros(num_nodes, dtype=np.float64)
    for tid in order:
        dst = int(np.argmin(loads))
        owners[tid] = dst
        loads[dst] += tile_weights[tid]
    return owners


def predict_remaining_load(
    t_w0: np.ndarray,
    rem_splat_cnt: np.ndarray,
    rem_patch_cnt: np.ndarray,
    w0_cyc: np.ndarray,
    w0_tok_cnt: np.ndarray,
    beta: float = 0.25,
    gamma: float = 20.0,
    eps: float = 1e-4,
    c_tile: float = 80.0,
):
    """
    Sec 5.1 exact piecewise remaining-load prediction model:
      W_rem(tau) = 0                                                if T^(0)_max <= eps
                 = (beta + (1 - beta) * sqrt(T^(0)_max)) * (n_s + gamma * n_p) otherwise
    Scaled to GPU hardware cycles using Stage-0 measured per-token rate + active tile HBM overhead.
    """
    skip_bitmap = t_w0 <= eps
    has_far = (rem_splat_cnt + rem_patch_cnt) > 0
    decay = beta + (1.0 - beta) * np.sqrt(np.clip(t_w0, 0.0, 1.0))
    raw_pred = np.where(skip_bitmap | (~has_far), 0.0, c_tile + decay * (rem_splat_cnt + gamma * rem_patch_cnt))
    valid = w0_tok_cnt > 20
    if np.any(valid):
        scale = float(np.median(w0_cyc[valid] / np.maximum(c_tile + w0_tok_cnt[valid], 1.0)))
    else:
        scale = 450.0
    return raw_pred * scale, skip_bitmap


def schedule_far_offload(
    own_base: np.ndarray,
    w0_cyc: np.ndarray,
    pred_rem_cyc: np.ndarray,
    rem_patch_cnt: np.ndarray,
    rem_splat_cnt: np.ndarray | None = None,
    rem_rx_ms: np.ndarray | None = None,
    pred_rem_gpu_ms: np.ndarray | None = None,
    stage_costs_list: list[np.ndarray] | None = None,
    stage_patch_list: list[np.ndarray] | None = None,
    stage_rx_list: list[np.ndarray] | None = None,
    num_nodes: int = 16,
    offload_frac: float = 0.05,
    patch_first: bool = True,
    gamma: float = 20.0,
    min_patch_share: float = 0.35,
    return_patch_ms: float = 0.0019,
    startup_merge_ms: float = 0.11,
    candidate_mask: np.ndarray | None = None,
):
    """
    Sec 5.2 Water-Fill Patch-First (or Splat-Agnostic for ablation) 1-hop far-stage task offloading.
    Drains per-stage far-depth stragglers smoothly onto idle helpers under strict bipartite
    donor -> helper roles using one unified 1-hop routing LUT, keeping helpers below stage peaks
    minus the 2KB patch return and O(1) merge margin.
    """
    ntiles = len(own_base)
    own_far = own_base.copy()
    k_budget = int(round(ntiles * offload_frac))
    moved = np.zeros(ntiles, dtype=bool)
    n_migrated = 0

    advertised = np.ones(ntiles, dtype=bool) if candidate_mask is None else candidate_mask
    if not patch_first:
        # True Splat-Agnostic baseline (Fig. 11b): balances predicted GPU compute cycles
        # without patch-vs-splat bandwidth awareness.
        tile_cost = pred_rem_cyc.copy()
        node_load = np.bincount(own_far, weights=tile_cost, minlength=num_nodes).astype(np.float64)
        for _ in range(k_budget):
            src = int(np.argmax(node_load))
            dst = int(np.argmin(node_load))
            if src == dst or (node_load[src] - node_load[dst]) <= 1.0e5:
                break
            cand = np.where((own_far == src) & advertised & (~moved) & (tile_cost > 4.0e4))[0]
            if len(cand) == 0:
                break
            feas = cand[tile_cost[cand] < (node_load[src] - node_load[dst]) * 0.95]
            if len(feas) == 0:
                break
            best = feas[int(np.argmax(tile_cost[feas]))]
            own_far[best] = dst
            node_load[src] -= tile_cost[best]
            node_load[dst] += tile_cost[best]
            moved[best] = True
            n_migrated += 1
        sync_bytes = math.ceil(ntiles / 8.0) + 8 * num_nodes + 4 * n_migrated
        return own_far, moved, n_migrated, int(sync_bytes)

    # Multi-stage water-fill path (default in full pipeline) or single-stage fallback
    if stage_costs_list is not None and stage_patch_list is not None and stage_rx_list is not None and len(stage_costs_list) > 0:
        costs_list = stage_costs_list
        patch_list = stage_patch_list
        rx_list = stage_rx_list
        use_ms = True
    elif pred_rem_gpu_ms is not None and rem_rx_ms is not None:
        costs_list = [rem_rx_ms + pred_rem_gpu_ms]
        patch_list = [rem_patch_cnt]
        rx_list = [rem_rx_ms]
        use_ms = True
    else:
        costs_list = [pred_rem_cyc.copy()]
        patch_list = [rem_patch_cnt]
        rx_list = [rem_patch_cnt * return_patch_ms]
        use_ms = False

    S = len(costs_list)
    node_s = np.zeros((S, num_nodes), dtype=np.float64)
    for si in range(S):
        node_s[si] = np.bincount(own_far, weights=costs_list[si], minlength=num_nodes).astype(np.float64)

    tot_patch = sum(patch_list)
    tot_rx = sum(rx_list)
    if use_ms:
        patch_share = np.clip((tot_patch * return_patch_ms) / np.maximum(tot_rx, 1e-9), 0.0, 1.0)
    elif rem_splat_cnt is not None:
        pw = gamma * rem_patch_cnt
        patch_share = pw / np.maximum(rem_splat_cnt + pw, 1e-6)
    else:
        patch_share = (tot_patch > 0).astype(np.float64)

    is_donor = np.zeros(num_nodes, dtype=bool)
    is_helper = np.zeros(num_nodes, dtype=bool)
    ret_unit = return_patch_ms if use_ms else 4.0e4
    base_margin = (startup_merge_ms + 0.03) if use_ms else 2.5e6
    peak_pad = 0.02 if use_ms else 1.0e5

    stage_w = np.ones(S, dtype=np.float64)
    stage_w[-1] = 1.25  # Final depth stage directly gates frame completion

    for _ in range(k_budget):
        gaps = (node_s.max(axis=1) - node_s.mean(axis=1)) * stage_w
        si = int(np.argmax(gaps))
        cand_srcs = np.where(~is_helper)[0]
        if len(cand_srcs) == 0:
            break
        src = int(cand_srcs[np.argmax(node_s[si, cand_srcs])])
        if node_s[si, src] <= node_s[si].mean() * 1.05:
            break

        peaks = node_s.max(axis=1, keepdims=True)
        headroom = peaks - node_s
        dst_score = headroom[si] + 0.5 * headroom.min(axis=0)
        dst_score[src] = -1e18
        dst_score[is_donor] = -1e18  # Strict 1-hop bipartite donor -> helper roles
        dst = int(np.argmax(dst_score))
        if dst_score[dst] <= -1e17:
            break
        if (node_s[si, src] - node_s[si, dst]) <= base_margin:
            break

        c_si = costs_list[si]
        # Strict Sec 5.2 Patch-First: migrate ONLY tiles carrying far-stage pre-blended 2KB patches
        cand = np.where((own_far == src) & advertised & (~moved) & (c_si > ret_unit * 0.9) & (patch_list[si] > 0))[0]
        if len(cand) == 0:
            cand = np.where((own_far == src) & advertised & (~moved) & (c_si > ret_unit * 0.9) & (tot_patch > 0))[0]
        if len(cand) == 0:
            break

        c_mat = np.stack([costs_list[k][cand] for k in range(S)], axis=0)
        new_dst = node_s[:, dst:dst + 1] + c_mat + ret_unit
        safe_all = np.all(new_dst < peaks - peak_pad, axis=0) & (new_dst[si] + base_margin < node_s[si, src])
        if not np.any(safe_all):
            break
        v_idx = np.where(safe_all)[0]
        score = c_si[cand[v_idx]] * (1.0 + 3.0 * patch_share[cand[v_idx]])
        best = cand[v_idx[int(np.argmax(score))]]

        own_far[best] = dst
        for k in range(S):
            node_s[k, src] -= costs_list[k][best]
            node_s[k, dst] += costs_list[k][best] + ret_unit
        is_donor[src] = True
        is_helper[dst] = True
        moved[best] = True
        n_migrated += 1

    sync_bytes = math.ceil(ntiles / 8.0) + 8 * num_nodes + 4 * n_migrated
    return own_far, moved, n_migrated, int(sync_bytes)
