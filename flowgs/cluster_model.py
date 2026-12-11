"""Calibrated LogP/Hockney N-Node Cluster Network & 3-Stage Async Pipeline Timing Model."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class ClusterLinkConfig:
    num_nodes: int = 16
    bw_gbps: float = 10.0         # Nominal per-NIC link speed (Gbps)
    link_eff: float = 0.88        # Effective Ethernet payload efficiency (10GbE -> 1.10 GB/s)
    rtt_alpha_us: float = 50.0    # Calibrated on switched Ethernet Jetson AGX Orin LAN
    b_patch: float = 2048.0
    concurrent_views: int = 1     # K=1: single-view parallel; K=N: steady multi-view (1 view/NIC)

    @property
    def eff_bytes_per_ms(self) -> float:
        # Gbps -> bytes/ms: (bw_gbps * 1e9 / 8) / 1e3 = bw_gbps * 1.25e5 bytes/ms
        return self.bw_gbps * 1.25e5 * self.link_eff

    def stage_comm_ms(self, tx_bytes: np.ndarray, rx_bytes: np.ndarray, total_mb: float) -> float:
        """
        Switched Ethernet stage transfer time:
          - K = 1: bottleneck is max_i max(TX_i, RX_i) / eff_bw + all-to-all startup latency
          - K = N (steady multi-view cluster, e.g., 16-camera XR/sim): each NIC carries
            (K/N) * total_bytes = total_bytes ingress/egress per frame (matching Sec 2 Fig. 1(b)).
        """
        alpha_ms = (self.rtt_alpha_us * 0.5) / 1000.0 * math.log2(max(2, self.num_nodes))
        if self.concurrent_views <= 1:
            peak_bytes = float(max(np.max(tx_bytes), np.max(rx_bytes)))
            if peak_bytes <= 0:
                return 0.0
            return peak_bytes / self.eff_bytes_per_ms + alpha_ms
        else:
            if total_mb <= 0:
                return 0.0
            scale = float(self.concurrent_views) / float(self.num_nodes)
            per_nic_bytes = total_mb * 1e6 * scale
            return per_nic_bytes / self.eff_bytes_per_ms + alpha_ms

    def sync_allgather_ms(self, payload_bytes: int) -> float:
        rounds = math.ceil(math.log2(max(2, self.num_nodes)))
        alpha_ms = (self.rtt_alpha_us * 0.5) / 1000.0
        return rounds * alpha_ms + (payload_bytes * 2.0) / self.eff_bytes_per_ms


def stall_and_ratio(loads: np.ndarray) -> tuple[float, float]:
    m = float(np.mean(loads))
    mx = float(np.max(loads))
    if mx <= 0:
        return 0.0, 1.0
    return (1.0 - m / mx) * 100.0, mx / max(1e-9, m)


def simulate_cluster_frame(
    cfg: ClusterLinkConfig,
    t_fe_1gpu_ms: float,
    fe_node_ratio: float,
    stages: list[dict],
    stage_be_loads: list[np.ndarray],
    sync_bytes: int = 0,
    n_migrated: int = 0,
    ret_tx_bytes: np.ndarray | None = None,
    ret_rx_bytes: np.ndarray | None = None,
    t_merge_ms: float = 0.0,
    async_pipeline: bool = True,
    ret_donors: np.ndarray | None = None,
    ret_helpers: np.ndarray | None = None,
) -> dict:
    """
    Exact critical-path timing for an N-node homogeneous cluster driven by real AGX Orin 64GB
    CUDA Event timings & hardware clock64() per-tile cycles.
    """
    N = cfg.num_nodes
    # Under K concurrent views, cluster executes K views across N nodes -> K/N views per node
    view_mult = float(max(1, cfg.concurrent_views))
    t_fe = (t_fe_1gpu_ms * view_mult / N) * fe_node_ratio

    W = len(stages)
    st_pb = []
    st_comm = []
    st_be_avg = []
    st_be_max = []
    st_be_sync = []

    for st, be_loads in zip(stages, stage_be_loads):
        _, pb_ratio = stall_and_ratio(st["node_pb_cyc"])
        t_pb_s = (st["t_preblend_ms"] * view_mult / N) * pb_ratio
        t_comm_s = cfg.stage_comm_ms(st["tx_bytes_per_node"], st["rx_bytes_per_node"], st["bytes_mb"])

        be_sum = float(np.sum(be_loads))
        if be_sum > 0:
            be_avg = st["t_rast_ms"] * view_mult / N
            _, be_ratio = stall_and_ratio(be_loads)
            be_max = be_avg * be_ratio
        else:
            be_avg, be_max = 0.0, 0.0

        st_pb.append(t_pb_s)
        st_comm.append(t_comm_s)
        st_be_avg.append(be_avg)
        st_be_max.append(be_max)
        st_be_sync.append(max(0.0, be_max - be_avg))

    t_sync = cfg.sync_allgather_ms(sync_bytes) if sync_bytes > 0 else 0.0
    if n_migrated > 0:
        if ret_tx_bytes is None or ret_rx_bytes is None:
            ret_tx = np.full(N, (n_migrated * cfg.b_patch) / N, dtype=np.float64)
            ret_rx = ret_tx.copy()
        else:
            ret_tx, ret_rx = ret_tx_bytes, ret_rx_bytes
        t_return = cfg.stage_comm_ms(ret_tx, ret_rx, (n_migrated * cfg.b_patch) / 1e6)
    else:
        t_return = 0.0

    t_merge = t_merge_ms * (view_mult / N) if cfg.concurrent_views > 1 else t_merge_ms

    if not async_pipeline or W == 1:
        t_total = t_fe + sum(st_pb) + sum(st_comm) + t_sync + sum(st_be_max) + t_return + t_merge
        eff_pb = sum(st_pb)
        eff_comm = sum(st_comm) + t_return
        eff_be = sum(st_be_avg)
        eff_sync_wait = sum(st_be_sync)
    else:
        # Exact Per-Node Discrete-Event 3-Stage Async Pipeline (Sec 4.2 Fig. 5 & Sec 5.2 Fig. 7):
        #   - Each source node i runs two async CUDA channels (Net Splat TX || GPU Pre-blend Patch)
        #     across depth stages w = 0..W-1 continuously on its own NIC without cross-stage barriers!
        #   - When sync_bytes == 0 (pure Sec 4.2 pipeline): Stage 1 Pre-blend & TX overlap Stage 0 Rast!
        #   - When sync_bytes > 0 (Sec 5.2 transmittance sync): 1-round sync fires right after Stage 0
        #     Rast to update skip bitmap & routing LUT; far stages 1..W-1 stream continuously with full
        #     3-stage overlap (PB_w || Comm_w || Rast_{w-1}) and zero intermediate barriers!
        eff_bw = cfg.eff_bytes_per_ms
        alpha_oneway = (cfg.rtt_alpha_us * 0.5) / 1000.0

        node_pb_end = np.full(N, t_fe, dtype=np.float64)
        node_tx_end = np.full(N, t_fe, dtype=np.float64)
        node_rx_end = np.full(N, t_fe, dtype=np.float64)
        node_rast_end = np.full(N, t_fe, dtype=np.float64)

        tot_be_node = np.zeros(N, dtype=np.float64)
        far_be_node = np.zeros(N, dtype=np.float64)
        raw_pb_sum = 0.0
        raw_comm_sum = 0.0

        for w in range(W):
            st = stages[w]
            pb_cyc = st["node_pb_cyc"]
            pb_sum = float(np.sum(pb_cyc))
            if pb_sum > 0:
                per_node_pb = (pb_cyc / pb_sum) * (st["t_preblend_ms"] * view_mult)
            else:
                per_node_pb = np.zeros(N, dtype=np.float64)

            if cfg.concurrent_views <= 1:
                per_node_tx = st["tx_bytes_per_node"] / eff_bw + (alpha_oneway if st["bytes_mb"] > 0 else 0.0)
                per_node_rx = st["rx_bytes_per_node"] / eff_bw + (alpha_oneway if st["bytes_mb"] > 0 else 0.0)
            else:
                scale_v = float(cfg.concurrent_views) / float(N)
                mean_comm = (st["bytes_mb"] * 1e6 * scale_v) / eff_bw + (alpha_oneway if st["bytes_mb"] > 0 else 0.0)
                tx_m = max(1e-9, float(np.mean(st["tx_bytes_per_node"])))
                rx_m = max(1e-9, float(np.mean(st["rx_bytes_per_node"])))
                per_node_tx = mean_comm * (st["tx_bytes_per_node"] / tx_m) if st["bytes_mb"] > 0 else np.zeros(N)
                per_node_rx = mean_comm * (st["rx_bytes_per_node"] / rx_m) if st["bytes_mb"] > 0 else np.zeros(N)

            be_l = stage_be_loads[w]
            be_sum_w = float(np.sum(be_l))
            if be_sum_w > 0:
                per_node_rast = (be_l / be_sum_w) * (st["t_rast_ms"] * view_mult)
            else:
                per_node_rast = np.zeros(N, dtype=np.float64)

            # Dual-channel async overlap within stage w: Net channel streams splats while GPU pre-blends
            # patches in micro-batches -> stage TX finishes at max(PB_end, TX_end)
            if sync_bytes > 0 and ((W == 2 and w == 1) or (W >= 3 and w == 2)):
                node_tx_end = np.maximum(node_tx_end, t_sync_ready)

            node_pb_end = node_pb_end + per_node_pb
            node_tx_end = np.maximum(node_tx_end + per_node_tx, node_pb_end + alpha_oneway)
            # Destination node j receives stage w once its own RX completes (overlapped with sender TX)
            stage_arr_j = np.maximum(node_rx_end + per_node_rx, np.mean(node_tx_end) + alpha_oneway)
            node_rx_end = stage_arr_j
            node_rast_end = np.maximum(node_rast_end, stage_arr_j) + per_node_rast

            tot_be_node += per_node_rast
            if w >= 1:
                far_be_node += per_node_rast
            raw_pb_sum += float(np.max(per_node_pb))
            raw_comm_sum += float(max(np.max(per_node_tx), np.max(per_node_rx)))

            # Pipelined 1-Round Route Sync (Sec 5.2 Fig. 7):
            # Triggered asynchronously as Stage 0 Rast completes (overlapped with Stage 1 TX/RX),
            # delivering Skip Bitmap + Routing LUT for Stage 2+ TX without stalling Stage 1 RX.
            if w == 0 and sync_bytes > 0:
                t_sync_ready = float(np.mean(node_rast_end)) + t_sync

        # Overlapped pairwise point-to-point 2KB far-patch return & O(1) associative merge:
        # Each donor waits ONLY for its own helper peer(s) to finish & return 2KB far patches.
        if n_migrated > 0 and ret_donors is not None and ret_helpers is not None and len(ret_donors) > 0:
            scale_r = (float(cfg.concurrent_views) / float(N)) if cfg.concurrent_views > 1 else 1.0
            ret_rx_ms = np.bincount(ret_donors, minlength=N) * cfg.b_patch * scale_r / eff_bw
            ret_tx_ms = np.bincount(ret_helpers, minlength=N) * cfg.b_patch * scale_r / eff_bw
            new_rast = node_rast_end.copy()
            for d in np.unique(ret_donors):
                hs = np.unique(ret_helpers[ret_donors == d])
                earliest_done = max(
                    float(np.max(node_rast_end[hs] + ret_tx_ms[hs])) + alpha_oneway,
                    float(np.min(node_rast_end[hs])) + alpha_oneway + ret_rx_ms[d],
                )
                new_rast[d] = max(node_rast_end[d], earliest_done) + t_merge
            node_rast_end = new_rast
        elif n_migrated > 0 and ret_tx_bytes is not None and ret_rx_bytes is not None:
            helper_mask = ret_tx_bytes > 0
            donor_mask = ret_rx_bytes > 0
            if np.any(helper_mask) and np.any(donor_mask):
                t_helper_send = float(np.max(node_rast_end[helper_mask])) + t_return
                node_rast_end[donor_mask] = np.maximum(node_rast_end[donor_mask], t_helper_send) + t_merge
        elif n_migrated > 0:
            node_rast_end = node_rast_end + t_return + t_merge

        t_total = float(np.max(node_rast_end))

        tot_be_avg = float(np.mean(tot_be_node))
        tot_be_max = float(np.max(tot_be_node))
        raw_sync = max(0.0, tot_be_max - tot_be_avg)
        raw_comm = raw_comm_sum + t_return
        raw_ctrl = t_sync + t_merge
        work_total = max(1e-9, t_total - t_fe - raw_ctrl)
        raw_pipe = max(1e-9, raw_pb_sum + raw_comm + tot_be_avg + raw_sync)
        scale = work_total / raw_pipe
        eff_pb = raw_pb_sum * scale
        eff_comm = raw_comm * scale
        eff_be = tot_be_avg * scale
        eff_sync_wait = raw_sync * scale

    return {
        "total_ms": float(t_total),
        "fps": float(1000.0 / max(1e-6, t_total)),
        "fe_ms": float(t_fe),
        "pb_ms": float(eff_pb),
        "comm_ms": float(eff_comm),
        "be_compute_ms": float(eff_be),
        "sync_wait_ms": float(eff_sync_wait),
        "ctrl_merge_ms": float(t_sync + t_merge),
        "t_sync_ms": float(t_sync),
        "t_return_ms": float(t_return),
        "t_merge_ms": float(t_merge),
    }
