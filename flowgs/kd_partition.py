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
