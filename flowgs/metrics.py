"""Request and batch latencies measured from the same batch release."""
from __future__ import annotations

import numpy as np


def concurrent_summary(batches):
    records = [r for batch in batches for r in batch]
    req = np.array([r["completion_ms"] for r in records], dtype=np.float64)
    if not len(req) or not np.isfinite(req).all() or np.any(req <= 0):
        raise ValueError("Expected finite positive completion times")
    k = len(batches[0])
    if any(len(b) != k for b in batches):
        raise ValueError("Inconsistent concurrency")
    batch = req.reshape(-1, k).max(axis=1)
    return {
        "concurrent_k": k, "num_batches": len(batches), "num_requests": len(records),
        "unique_views": len({r["view_idx"] for r in records}),
        "req_p95_ms": float(np.percentile(req, 95)),
        "req_p99_ms": float(np.percentile(req, 99)),
        "batch_med_ms": float(np.median(batch)),
        "batch_p95_ms": float(np.percentile(batch, 95)),
        "batch_p99_ms": float(np.percentile(batch, 99)),
        "agg_fps": float(k * 1000 / np.median(batch)),
        "batch_ms": batch.tolist(), "requests": batches,
    }
