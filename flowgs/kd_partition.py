"""Sec 3: Offline Balanced 3D KD-Tree Partitioning, Subtree Interleaving, and O(M) Front-to-Back Traversal."""
from __future__ import annotations

import math
import time
import numpy as np


def build_kdtree_microshards(means_np: np.ndarray, M: int = 256, N: int = 16):
    """
    Partition 3D Gaussian centers into M balanced KD-Tree micro-shards and assign adjacent leaf
    shards to distinct peer GPUs via deterministic subtree permutation interleaving.

    Returns:
        shard_ids: int32 [G] micro-shard ID in [0, M)
        tree: nested dict storing exact internal split planes (axis, split_val)
        shard_to_node: int32 [M] peer GPU owner in [0, N)
        build_time_s: float offline KD-Tree build + interleave wall-clock time (s)
    """
    t0 = time.perf_counter()
    n_pts = means_np.shape[0]
    assert M >= 1, f"M={M} must be >= 1"
    shard_ids = np.zeros(n_pts, dtype=np.int32)
    indices = np.arange(n_pts, dtype=np.int32)

    def rec(idx_arr: np.ndarray, level: int, sid_offset: int, m_parts: int):
        if m_parts <= 1:
            shard_ids[idx_arr] = sid_offset
            return {"leaf": True, "sid": sid_offset}
        left_m = m_parts // 2
        right_m = m_parts - left_m
        axis = level % 3
        vals = means_np[idx_arr, axis]
        mid = int(round(len(idx_arr) * (left_m / float(m_parts))))
        mid = max(1, min(len(idx_arr) - 1, mid))
        part = np.argpartition(vals, mid)
        left_idx = idx_arr[part[:mid]]
        right_idx = idx_arr[part[mid:]]
        split_val = float(vals[part[mid]])
        return {
            "leaf": False,
            "axis": axis,
            "split": split_val,
            "left": rec(left_idx, level + 1, sid_offset, left_m),
            "right": rec(right_idx, level + 1, sid_offset + left_m, right_m),
        }

    tree = rec(indices, 0, 0, M)

    # Subtree permutation interleaving: every contiguous block of N spatial sibling shards
    # is bijectively mapped onto all N peer GPUs using a stride/XOR permutation per group.
    shard_to_node = np.zeros(M, dtype=np.int32)
    is_pow2_n = (N & (N - 1)) == 0
    for sid in range(M):
        grp = sid // N
        pos = sid % N
        if is_pow2_n:
            shard_to_node[sid] = (pos ^ (grp % N)) % N
        else:
            shard_to_node[sid] = (pos + grp) % N

    build_time_s = time.perf_counter() - t0
    return shard_ids, tree, shard_to_node, build_time_s


def bsp_front_to_back_order(tree: dict, cam_pos: np.ndarray) -> list[int]:
    """O(M) acyclic front-to-back visibility traversal pi(o) given camera origin cam_pos."""
    order: list[int] = []

    def walk(node: dict):
        if node["leaf"]:
            order.append(node["sid"])
            return
        if cam_pos[node["axis"]] < node["split"]:
            walk(node["left"])
            walk(node["right"])
        else:
            walk(node["right"])
            walk(node["left"])

    walk(tree)
    return order


def extract_kdtree_aabbs(tree: dict, M: int) -> np.ndarray:
    """
    Extract the M exact disjoint 3D axis-aligned bounding boxes [lo_x, lo_y, lo_z, hi_x, hi_y, hi_z]
    defined by the KD-Tree split planes (unbounded outer faces use +/-1e30).
    """
    aabbs = np.zeros((M, 6), dtype=np.float32)

    def walk(node: dict, lo: np.ndarray, hi: np.ndarray):
        if node["leaf"]:
            sid = node["sid"]
            aabbs[sid, :3] = lo
            aabbs[sid, 3:] = hi
            return
        ax = node["axis"]
        sp = float(node["split"])
        hi_l = hi.copy()
        hi_l[ax] = sp
        lo_r = lo.copy()
        lo_r[ax] = sp
        walk(node["left"], lo, hi_l)
        walk(node["right"], lo_r, hi)

    walk(tree, np.full(3, -1e30, dtype=np.float64), np.full(3, 1e30, dtype=np.float64))
    return aabbs


def build_retinags_boundary_membership(
    means_np: np.ndarray,
    scales_np: np.ndarray,
    tree: dict,
    M: int,
    sigma_mult: float = 3.33,
):
    """
    Faithful RetinaGS boundary primitive ownership: replicate any 3D Gaussian whose
    3D support box (center +/- sigma_mult * max_scale) straddles KD-Tree split planes
    to every overlapped spatial sub-volume leaf m in [0, M).

    Returns:
        aabbs: float32 [M, 6] disjoint leaf sub-volume AABBs
        g_offsets: int64 [G + 1] CSR offsets into g_shards per Gaussian
        g_shards: int32 [E] overlapped leaf shard IDs per Gaussian
        dup_factor: float E / G boundary replication factor
    """
    n_pts = means_np.shape[0]
    rad = sigma_mult * np.max(scales_np, axis=1).astype(np.float32)
    rad = np.nan_to_num(rad, nan=0.0, posinf=0.0, neginf=0.0)
    aabbs = extract_kdtree_aabbs(tree, M)

    leaf_g_lists: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(M)]

    def walk(node: dict, idx_arr: np.ndarray):
        if idx_arr.size == 0:
            return
        if node["leaf"]:
            leaf_g_lists[node["sid"]] = idx_arr
            return
        ax = node["axis"]
        sp = float(node["split"])
        c = means_np[idx_arr, ax]
        r = rad[idx_arr]
        left_mask = (c - r) < sp
        right_mask = (c + r) >= sp
        walk(node["left"], idx_arr[left_mask])
        walk(node["right"], idx_arr[right_mask])

    walk(tree, np.arange(n_pts, dtype=np.int32))

    all_g = np.concatenate(leaf_g_lists) if M > 0 else np.empty(0, dtype=np.int32)
    all_s = np.concatenate([
        np.full(arr.size, sid, dtype=np.int32) for sid, arr in enumerate(leaf_g_lists)
    ]) if M > 0 else np.empty(0, dtype=np.int32)

    # Sort by Gaussian ID to construct CSR [g_offsets, g_shards]
    order = np.argsort(all_g, kind="mergesort")
    sorted_g = all_g[order]
    g_shards = all_s[order]
    counts = np.bincount(sorted_g, minlength=n_pts)
    g_offsets = np.zeros(n_pts + 1, dtype=np.int64)
    g_offsets[1:] = np.cumsum(counts, dtype=np.int64)
    dup_factor = float(g_shards.size) / max(1, n_pts)
    return aabbs, g_offsets, g_shards, dup_factor
