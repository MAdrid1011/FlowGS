"""Per-stage predictions sent to tile owners in the existing Stage-0 splat exchange."""
from __future__ import annotations

import numpy as np
import torch

from .amortized_selector import select_hybrid_representation


def predict_far_counts(fid, tiles, shards, stages, shard_to_node, base, pv, n_nodes,
                       far_start, num_stages, mode, *, per_stage: bool = False):
    """Count splat intersections and distinct remote patch candidates *before* interval fallback.

    A shard spanning two stages is tested twice. Combining stages before selection
    would allow two subthreshold groups to create a phantom patch. When ``per_stage``
    is True, preserves separate counts for each far stage ``w in [far_start, num_stages)``
    with shape ``(ntiles, S, 2)`` so Stage-0 sync enforces per-stage bottleneck bounds.
    """
    ntiles = base.numel()
    n_far = max(1, num_stages - far_start)
    if per_stage:
        counts = torch.zeros((ntiles, n_far, 2), dtype=torch.long, device=base.device)
    else:
        counts = torch.zeros((ntiles, 2), dtype=torch.long, device=base.device)
    for idx, w in enumerate(range(far_start, num_stages)):
        active = stages == w
        t, sh = tiles[active].long(), shards[active].long()
        if not t.numel():
            continue
        sel = select_hybrid_representation(
            fid[active], t, sh, shard_to_node, base, ntiles=ntiles, num_nodes=n_nodes,
            mode=mode, use_interval_split=False, m2d=pv["m2d"], radii=pv["radii"],
            tw=pv["tw"], th=pv["th_n"],
        )
        patch = sel["isect_in_core_patch"]
        groups = torch.unique(sh[patch] * ntiles + t[patch])
        s_cnt = torch.bincount(t[~patch], minlength=ntiles)
        p_cnt = torch.bincount(groups % ntiles, minlength=ntiles)
        if per_stage:
            counts[:, idx, 0] += s_cnt
            counts[:, idx, 1] += p_cnt
        else:
            counts[:, 0] += s_cnt
            counts[:, 1] += p_cnt
    return counts.cpu().numpy()


def attach_far_counts(buffers, counts, owners, rank):
    """Prefix each peer's S0 stream with two uint16 counts (4 B/tile/far-stage) per home tile."""
    clipped = np.clip(counts, 0, np.iinfo(np.uint16).max).astype(np.uint16)
    out = list(buffers)
    sent = 0
    for dst, buf in enumerate(buffers):
        if dst == rank:
            continue
        header = clipped[owners == dst].view(np.uint8).ravel()
        out[dst] = torch.cat((torch.from_numpy(header.copy()), buf))
        sent += header.nbytes
    return out, sent


def split_far_counts(received, lengths, counts, owners, rank):
    """Restore S0 splats and the owner's compute counts, patch counts and remote splat counts."""
    mine = owners == rank
    n_mine = int(mine.sum())
    per_stage = counts.ndim == 3
    n_far = counts.shape[1] if per_stage else 1
    bytes_per_tile = 4 * n_far
    size = n_mine * bytes_per_tile
    remote = np.zeros((n_mine, n_far, 2) if per_stage else (n_mine, 2), dtype=np.int64)
    splats = []
    for src, chunk in enumerate(received.split(lengths)):
        if src == rank:
            if chunk.numel():
                raise ValueError("Unexpected self-transfer")
            continue
        if chunk.numel() < size or (chunk.numel() - size) % 48:
            raise ValueError("Invalid Stage-0 work header or splat record size")
        hdr = chunk[:size].numpy().view(np.uint16)
        hdr = hdr.reshape(n_mine, n_far, 2) if per_stage else hdr.reshape(n_mine, 2)
        remote += hdr.astype(np.int64)
        splats.append(chunk[size:])
    total = np.zeros_like(counts, dtype=np.int64)
    total[mine] = counts[mine] + remote
    if per_stage:
        rx_splats = np.zeros((len(owners), n_far), dtype=np.int64)
        rx_splats[mine] = remote[:, :, 0]
        flat = torch.cat(splats) if splats else received[:0]
        return flat, (total[:, :, 0], total[:, :, 1], rx_splats)
    rx_splats = np.zeros(len(owners), dtype=np.int64)
    rx_splats[mine] = remote[:, 0]
    flat = torch.cat(splats) if splats else received[:0]
    return flat, (total[:, 0], total[:, 1], rx_splats)
