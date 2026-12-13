"""Per-stage predictions sent to tile owners in the existing Stage-0 splat exchange."""
from __future__ import annotations

import numpy as np
import torch

from .amortized_selector import select_hybrid_representation


def predict_far_counts(fid, tiles, shards, stages, shard_to_node, base, pv, n_nodes,
                       far_start, num_stages, mode):
    """Count splat intersections and distinct remote patch candidates *before* interval fallback.

    A shard spanning two stages is tested twice. Combining stages before selection
    would allow two subthreshold groups to create a phantom patch.
    """
    ntiles = base.numel()
    counts = torch.zeros((ntiles, 2), dtype=torch.long, device=base.device)
    for w in range(far_start, num_stages):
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
        counts[:, 0] += torch.bincount(t[~patch], minlength=ntiles)
        counts[:, 1] += torch.bincount(groups % ntiles, minlength=ntiles)
    return counts.cpu().numpy()


def attach_far_counts(buffers, counts, owners, rank):
    """Prefix each peer's S0 stream with two int32 counts per home tile, in tile order."""
    if counts.max(initial=0) > np.iinfo(np.int32).max:
        raise OverflowError("Far-stage count exceeds the int32 wire format")
    out = list(buffers)
    sent = 0
    for dst, buf in enumerate(buffers):
        if dst == rank:
            continue
        header = counts[owners == dst].astype(np.int32).view(np.uint8).ravel()
        out[dst] = torch.cat((torch.from_numpy(header), buf))
        sent += header.nbytes
    return out, sent


def split_far_counts(received, lengths, counts, owners, rank):
    """Restore S0 splats and the owner's compute counts, patch counts and remote splat counts."""
    mine = owners == rank
    size = int(mine.sum()) * 8
    remote = np.zeros((size // 8, 2), dtype=np.int64)
    splats = []
    for src, chunk in enumerate(received.split(lengths)):
        if src == rank:
            if chunk.numel():
                raise ValueError("Unexpected self-transfer")
            continue
        if chunk.numel() < size or (chunk.numel() - size) % 48:
            raise ValueError("Invalid Stage-0 work header or splat record size")
        remote += chunk[:size].numpy().view(np.int32).reshape(-1, 2)
        splats.append(chunk[size:])
    total = np.zeros_like(counts, dtype=np.int64)
    total[mine] = counts[mine] + remote
    rx_splats = np.zeros(len(owners), dtype=np.int64)
    rx_splats[mine] = remote[:, 0]
    flat = torch.cat(splats) if splats else received[:0]
    return flat, (total[:, 0], total[:, 1], rx_splats)
