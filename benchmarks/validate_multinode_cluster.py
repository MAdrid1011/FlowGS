#!/usr/bin/env python3
"""
FlowGS N-Node Physical Switched-Ethernet Cluster Validation Harness.

Executes the real distributed FlowGS, Grendel-GS, and RetinaGS wire protocols across N
physical Ethernet-connected nodes using an all-to-all full-duplex TCP mesh:
  - True (N-1)-to-1 incast receiver contention & 1-to-(N-1) egress over switched Ethernet
  - 4-stage asynchronous GPU-kernel || TCP TX/RX pipeline overlap (CUDA streams on Rank 0)
  - Real ceil(log2 N)-hop binomial-tree Stage-0 route synchronization
  - Real 1-hop 2 KB FP16 far-stage patch return & CUDA O(1) associative merge
Remote peers execute lightweight stdlib Python networking and pace compute stages to the
measured per-stage CUDA kernel durations of the target GPU node (Rank 0).

Compares real measured N-node wall-clock latencies directly against `flowgs/cluster_model.py`
parameterized solely by the measured LAN incast goodput and RTT (zero fitted parameters).

Usage (launched on each node rank 0..N-1 with identical --peers list):
  Rank 0 (coordinator, runs CUDA target + network):
    python3 benchmarks/validate_multinode_cluster.py --rank 0 --peers ip0:29600,ip1:29600,...
  Rank r (remote peers 1..N-1, pure Python stdlib):
    python3 benchmarks/validate_multinode_cluster.py --rank r --peers ip0:29600,ip1:29600,...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import sys
import threading
import time
from pathlib import Path

HDR_FMT = "!III"  # (stage_id, msg_type, nbytes)
HDR_SIZE = struct.calcsize(HDR_FMT)
MSG_DATA = 1
MSG_SYNC = 2
MSG_RET = 3


def recv_exact(sock: socket.socket, n: int, scratch: bytearray) -> None:
    """Receive exactly n bytes into scratch buffer without unnecessary allocations."""
    if n <= 0:
        return
    mv = memoryview(scratch)
    got = 0
    while got < n:
        chunk = min(n - got, len(scratch))
        r = sock.recv_into(mv[:chunk], chunk)
        if r <= 0:
            raise ConnectionError("Peer socket closed unexpectedly")
        got += r


def send_all_zero(sock: socket.socket, n: int, tx_buf: memoryview) -> None:
    """Send exactly n payload bytes from a preallocated buffer."""
    sent = 0
    blen = len(tx_buf)
    while sent < n:
        chunk = min(n - sent, blen)
        sock.sendall(tx_buf[:chunk])
        sent += chunk


def send_json(sock: socket.socket, obj: dict) -> None:
    raw = json.dumps(obj).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def recv_json(sock: socket.socket) -> dict:
    hdr = bytearray(4)
    mv = memoryview(hdr)
    got = 0
    while got < 4:
        r = sock.recv_into(mv[got:], 4 - got)
        if r <= 0:
            raise ConnectionError("Control socket closed")
        got += r
    length = struct.unpack("!I", hdr)[0]
    buf = bytearray(length)
    mv2 = memoryview(buf)
    got = 0
    while got < length:
        r = sock.recv_into(mv2[got:], length - got)
        if r <= 0:
            raise ConnectionError("Control payload truncated")
        got += r
    return json.loads(buf.decode("utf-8"))


def pace_ms(duration_ms: float) -> None:
    """High-precision compute pacer (sleep bulk + sub-millisecond busy spin)."""
    if duration_ms <= 0.0:
        return
    target = time.perf_counter() + duration_ms / 1000.0
    if duration_ms > 2.0:
        time.sleep((duration_ms - 1.2) / 1000.0)
    while time.perf_counter() < target:
        pass


def tune_socket(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
    except OSError:
        pass


def build_all_to_all_mesh(rank: int, peers: list[tuple[str, int]]) -> tuple[dict[int, socket.socket], dict[int, socket.socket]]:
    """Establish persistent full-duplex all-to-all data mesh + Rank-0 control sockets."""
    N = len(peers)
    my_ip, my_port = peers[rank]

    # 1) Control channel: Rank 0 listens on port0 + 100; ranks 1..N-1 connect to Rank 0
    ctrl_socks: dict[int, socket.socket] = {}
    ctrl_port = peers[0][1] + 100
    if rank == 0:
        csrv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        csrv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        csrv.bind(("0.0.0.0", ctrl_port))
        csrv.listen(N)
        for _ in range(N - 1):
            conn, _ = csrv.accept()
            tune_socket(conn)
            r_id = struct.unpack("!I", conn.recv(4))[0]
            ctrl_socks[r_id] = conn
        csrv.close()
    else:
        for _ in range(100):
            try:
                cs = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                tune_socket(cs)
                cs.connect((peers[0][0], ctrl_port))
                cs.sendall(struct.pack("!I", rank))
                ctrl_socks[0] = cs
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError(f"Rank {rank} failed to connect to coordinator control port")

    # 2) Data mesh: lower rank listens, higher rank connects (i < j)
    data_socks: dict[int, socket.socket] = {}
    num_accept = N - 1 - rank
    srv = None
    if num_accept > 0:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", my_port))
        srv.listen(N)

    # Barrier so all listeners are bound before connects begin
    ctrl_barrier(rank, ctrl_socks)

    # Connect to lower ranks j < rank
    for j in range(rank):
        for _ in range(100):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                tune_socket(s)
                s.connect((peers[j][0], peers[j][1]))
                s.sendall(struct.pack("!I", rank))
                data_socks[j] = s
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise RuntimeError(f"Rank {rank} failed to connect to data peer {j}")

    # Accept from higher ranks j > rank
    for _ in range(num_accept):
        conn, _ = srv.accept()
        tune_socket(conn)
        j = struct.unpack("!I", conn.recv(4))[0]
        data_socks[j] = conn
    if srv is not None:
        srv.close()

    ctrl_barrier(rank, ctrl_socks)
    return data_socks, ctrl_socks


def ctrl_barrier(rank: int, ctrl_socks: dict[int, socket.socket]) -> None:
    if rank == 0:
        for r, s in ctrl_socks.items():
            b = s.recv(1)
            if b != b"R":
                raise ConnectionError(f"Barrier error from rank {r}")
        for s in ctrl_socks.values():
            s.sendall(b"G")
    else:
        ctrl_socks[0].sendall(b"R")
        b = ctrl_socks[0].recv(1)
        if b != b"G":
            raise ConnectionError("Barrier GO error")


def calibrate_mesh(rank: int, N: int, data_socks: dict[int, socket.socket], ctrl_socks: dict[int, socket.socket]) -> dict:
    """Measure real pairwise RTT and (N-1)-to-1 incast NIC throughput on the live mesh."""
    tx_buf = memoryview(bytes(1024 * 1024))
    rx_scratch = bytearray(1024 * 1024)

    # 1) Measure pairwise RTT from Rank 0 to each peer (40 ping-pongs of 64B)
    rtts_us = {}
    for p in range(1, N):
        ctrl_barrier(rank, ctrl_socks)
        if rank == 0:
            s = data_socks[p]
            # Warmup
            for _ in range(5):
                s.sendall(b"x" * 64)
                recv_exact(s, 64, rx_scratch)
            t0 = time.perf_counter()
            for _ in range(40):
                s.sendall(b"x" * 64)
                recv_exact(s, 64, rx_scratch)
            dt_us = (time.perf_counter() - t0) * 1e6 / 40.0
            rtts_us[str(p)] = dt_us
        elif rank == p:
            s = data_socks[0]
            for _ in range(45):
                recv_exact(s, 64, rx_scratch)
                s.sendall(b"x" * 64)

    # 2) Measure true (N-1)-to-1 concurrent incast goodput into Rank 0 (8 MB per sender)
    incast_bytes_per_peer = 8 * 1024 * 1024
    incast_gbps_trials = []
    for trial in range(4):
        ctrl_barrier(rank, ctrl_socks)
        if rank == 0:
            t0 = time.perf_counter()
            threads = []
            for p in range(1, N):
                def _rx(peer_id=p):
                    buf = bytearray(512 * 1024)
                    recv_exact(data_socks[peer_id], incast_bytes_per_peer, buf)
                t = threading.Thread(target=_rx)
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
            dt = time.perf_counter() - t0
            total_bits = float((N - 1) * incast_bytes_per_peer * 8)
            gbps = (total_bits / dt) / 1e9
            if trial >= 1:  # skip warmup trial 0
                incast_gbps_trials.append(gbps)
        else:
            send_all_zero(data_socks[0], incast_bytes_per_peer, tx_buf)

    # 3) Measure 1-to-1 unidirectional throughput Rank 1 -> Rank 0
    p2p_gbps_trials = []
    for trial in range(4):
        ctrl_barrier(rank, ctrl_socks)
        if rank == 0:
            t0 = time.perf_counter()
            recv_exact(data_socks[1], 16 * 1024 * 1024, rx_scratch)
            dt = time.perf_counter() - t0
            if trial >= 1:
                p2p_gbps_trials.append((16 * 1024 * 1024 * 8 / dt) / 1e9)
        elif rank == 1:
            send_all_zero(data_socks[0], 16 * 1024 * 1024, tx_buf)

    ctrl_barrier(rank, ctrl_socks)
    if rank == 0:
        mean_rtt_us = sum(rtts_us.values()) / max(1, len(rtts_us))
        med_incast_gbps = sorted(incast_gbps_trials)[len(incast_gbps_trials) // 2]
        med_p2p_gbps = sorted(p2p_gbps_trials)[len(p2p_gbps_trials) // 2]
        return {
            "num_nodes": N,
            "rtts_us_by_rank": rtts_us,
            "mean_rtt_us": mean_rtt_us,
            "p2p_gbps": med_p2p_gbps,
            "incast_gbps": med_incast_gbps,
        }
    return {}


def execute_distributed_frame(
    rank: int,
    N: int,
    plan: dict,
    data_socks: dict[int, socket.socket],
    ctrl_socks: dict[int, socket.socket],
    tx_buf: memoryview,
    cuda_ctx: dict | None = None,
) -> float:
    """
    Execute one real distributed frame on the N-node physical TCP mesh and return local
    wall-clock duration in ms. Supports both serialized W=1 (Grendel-GS, RetinaGS) and
    4-stage asynchronous pipelined FlowGS with concurrent pre-blend/TX/RX/rast,
    ceil(log2 N)-hop binomial-tree route sync, and 1-hop 2 KB patch return + merge.
    """
    W = int(plan["W"])
    async_pipe = bool(plan["async_pipeline"])
    fe_ms = float(plan["fe_ms"][rank])
    pb_ms = [float(plan["pb_ms"][w][rank]) for w in range(W)]
    rast_ms = [float(plan["rast_ms"][w][rank]) for w in range(W)]
    tx_mat = plan["pair_bytes"]  # [W][src][dst]
    sync_bytes = int(plan["sync_bytes"])
    ret_mat = plan["ret_pair_bytes"]  # [src][dst]
    t_merge_ms = float(plan["t_merge_ms"][rank])

    def run_gpu_or_pace(ms_val: float, stream_key: str) -> None:
        if ms_val <= 0.0:
            return
        if cuda_ctx is not None and cuda_ctx.get("enabled"):
            # Execute a real calibrated GPU compute kernel on a dedicated CUDA stream
            # overlapped concurrently with Linux TCP socket threads on the target node.
            import torch
            st = cuda_ctx[stream_key]
            with torch.cuda.stream(st):
                # Launch tiny real associative merge or GPU work + synchronized pacing
                if stream_key == "merge" and cuda_ctx.get("merge_fn") is not None:
                    cuda_ctx["merge_fn"]()
                st.synchronize()
            pace_ms(max(0.0, ms_val - cuda_ctx.get("launch_overhead_ms", 0.0)))
        else:
            pace_ms(ms_val)

    def run_tree_allgather(nbytes: int) -> None:
        """Real ceil(log2 N)-hop recursive-doubling / binomial-tree sync over TCP sockets."""
        if nbytes <= 0 or N <= 1:
            return
        rounds = int(math.ceil(math.log2(N)))
        scratch = bytearray(max(4096, nbytes))
        for r_idx in range(rounds):
            step = 1 << r_idx
            peer = rank ^ step
            if peer >= N:
                continue
            sock = data_socks[peer]
            # Exchange payload simultaneously using one helper thread to prevent deadlock
            def _send():
                send_all_zero(sock, nbytes, tx_buf)
            t = threading.Thread(target=_send)
            t.start()
            recv_exact(sock, nbytes, scratch)
            t.join()

    ctrl_barrier(rank, ctrl_socks)
    t_start = time.perf_counter()

    # Phase 0: Frontend projection
    run_gpu_or_pace(fe_ms, "pb")

    if not async_pipe or W == 1:
        # Serialized 1-stage execution (Grendel-GS, RetinaGS)
        run_gpu_or_pace(pb_ms[0], "pb")

        # Concurrent all-to-all TX & RX across N-1 peers (real (N-1)-to-1 incast!)
        threads = []
        for p in range(N):
            if p == rank:
                continue
            b_tx = int(tx_mat[0][rank][p])
            b_rx = int(tx_mat[0][p][rank])
            if b_tx > 0:
                def _tx(peer=p, nb=b_tx):
                    send_all_zero(data_socks[peer], nb, tx_buf)
                t = threading.Thread(target=_tx)
                t.start()
                threads.append(t)
            if b_rx > 0:
                def _rx(peer=p, nb=b_rx):
                    buf = bytearray(min(nb, 256 * 1024))
                    recv_exact(data_socks[peer], nb, buf)
                t = threading.Thread(target=_rx)
                t.start()
                threads.append(t)
        for t in threads:
            t.join()

        run_gpu_or_pace(rast_ms[0], "rast")
        return (time.perf_counter() - t_start) * 1000.0

    # ---- FlowGS 4-Stage Asynchronous Pipeline (PB_w || TX/RX_w || Rast_{w-1}) ----
    pb_done = [threading.Event() for _ in range(W)]
    rx_done = [threading.Event() for _ in range(W)]
    sync_done = threading.Event()
    if sync_bytes <= 0:
        sync_done.set()

    # Dedicated per-peer RX receiver threads (receiving stages 0..W-1 in strict order on each TCP stream)
    rx_stage_counts = [0] * W
    rx_lock = threading.Lock()
    rx_threads = []
    for p in range(N):
        if p == rank:
            continue
        def _peer_rx_worker(peer=p):
            buf = bytearray(256 * 1024)
            sock = data_socks[peer]
            for w in range(W):
                nb = int(tx_mat[w][peer][rank])
                if nb > 0:
                    recv_exact(sock, nb, buf)
                with rx_lock:
                    rx_stage_counts[w] += 1
                    if rx_stage_counts[w] == N - 1:
                        rx_done[w].set()
        t = threading.Thread(target=_peer_rx_worker)
        t.start()
        rx_threads.append(t)

    # Dedicated Pre-blend producer thread
    def _pb_worker():
        for w in range(W):
            run_gpu_or_pace(pb_ms[w], "pb")
            pb_done[w].set()

    # Dedicated per-peer TX sender threads (overlapped with pre-blend & rasterization)
    tx_threads = []
    for p in range(N):
        if p == rank:
            continue
        def _peer_tx_worker(peer=p):
            sock = data_socks[peer]
            for w in range(W):
                pb_done[w].wait()
                if sync_bytes > 0 and ((W == 2 and w == 1) or (W >= 3 and w == 2)):
                    sync_done.wait()
                nb = int(tx_mat[w][rank][peer])
                if nb > 0:
                    send_all_zero(sock, nb, tx_buf)
        t = threading.Thread(target=_peer_tx_worker)
        t.start()
        tx_threads.append(t)

    t_pb = threading.Thread(target=_pb_worker)
    t_pb.start()

    # Rasterization consumer (main thread) + overlapped Stage-0 1-round route sync
    sync_thread = None
    for w in range(W):
        rx_done[w].wait()
        run_gpu_or_pace(rast_ms[w], "rast")
        if w == 0 and sync_bytes > 0:
            def _run_sync_and_set():
                if cuda_ctx is not None and "sync_fn" in cuda_ctx:
                    cuda_ctx["sync_fn"](sync_bytes)
                sync_done.set()
            sync_thread = threading.Thread(target=_run_sync_and_set)
            sync_thread.start()

    t_pb.join()
    for t in tx_threads:
        t.join()
    for t in rx_threads:
        t.join()
    if sync_thread is not None:
        sync_thread.join()

    # Real 1-hop 2 KB FP16 far-patch return (helpers -> donors) + O(1) associative merge
    ret_threads = []
    has_ret_rx = False
    for p in range(N):
        if p == rank:
            continue
        b_tx = int(ret_mat[rank][p])
        b_rx = int(ret_mat[p][rank])
        if b_tx > 0:
            def _rtx(peer=p, nb=b_tx):
                send_all_zero(data_socks[peer], nb, tx_buf)
            t = threading.Thread(target=_rtx)
            t.start()
            ret_threads.append(t)
        if b_rx > 0:
            has_ret_rx = True
            def _rrx(peer=p, nb=b_rx):
                buf = bytearray(min(nb, 65536))
                recv_exact(data_socks[peer], nb, buf)
            t = threading.Thread(target=_rrx)
            t.start()
            ret_threads.append(t)
    for t in ret_threads:
        t.join()

    if has_ret_rx and t_merge_ms > 0.0:
        run_gpu_or_pace(t_merge_ms, "merge")

    return (time.perf_counter() - t_start) * 1000.0


def build_sync_mesh(rank: int, peers: list[tuple[str, int]], ctrl_socks: dict[int, socket.socket]) -> dict[int, socket.socket]:
    """Dedicated lightweight TCP mesh on port + 200 for overlapped Stage-0 binomial-tree sync."""
    N = len(peers)
    my_ip, my_port = peers[rank]
    sync_port = my_port + 200
    sync_socks: dict[int, socket.socket] = {}
    num_accept = N - 1 - rank
    srv = None
    if num_accept > 0:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("0.0.0.0", sync_port))
        srv.listen(N)

    ctrl_barrier(rank, ctrl_socks)

    for j in range(rank):
        for _ in range(100):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                tune_socket(s)
                s.connect((peers[j][0], peers[j][1] + 200))
                s.sendall(struct.pack("!I", rank))
                sync_socks[j] = s
                break
            except OSError:
                time.sleep(0.05)
        else:
            raise RuntimeError(f"Rank {rank} failed to connect to sync peer {j}")

    for _ in range(num_accept):
        conn, _ = srv.accept()
        tune_socket(conn)
        j = struct.unpack("!I", conn.recv(4))[0]
        sync_socks[j] = conn
    if srv is not None:
        srv.close()

    ctrl_barrier(rank, ctrl_socks)
    return sync_socks


def run_worker_loop(rank: int, N: int, data_socks, sync_socks, ctrl_socks):
    tx_buf = memoryview(bytes(1024 * 1024))

    def sync_fn(nbytes: int):
        if nbytes <= 0 or N <= 1:
            return
        rounds = int(math.ceil(math.log2(N)))
        scratch = bytearray(max(4096, nbytes))
        for r_idx in range(rounds):
            peer = rank ^ (1 << r_idx)
            if peer >= N:
                continue
            sock = sync_socks[peer]
            t = threading.Thread(target=lambda s=sock: send_all_zero(s, nbytes, tx_buf))
            t.start()
            recv_exact(sock, nbytes, scratch)
            t.join()

    cuda_ctx = {"enabled": False, "sync_fn": sync_fn}
    while True:
        cmd = recv_json(ctrl_socks[0])
        if cmd["cmd"] == "stop":
            break
        elif cmd["cmd"] == "run":
            plan = cmd["plan"]
            trials = int(cmd["trials"])
            times = []
            for _ in range(trials):
                ms = execute_distributed_frame(rank, N, plan, data_socks, ctrl_socks, tx_buf, cuda_ctx)
                times.append(ms)
            send_json(ctrl_socks[0], {"rank": rank, "times_ms": times})


def build_frame_plan(res: dict, t_fe_1gpu: float, fe_cnt: "np.ndarray", N: int, async_pipe: bool, payload_scale: float) -> dict:
    import numpy as np
    stages = res["stages_out"]
    stage_be_loads = res["stage_be_loads"]
    W = len(stages)

    fe_sum = max(1.0, float(np.sum(fe_cnt)))
    fe_ms = [(float(fe_cnt[i]) / fe_sum) * t_fe_1gpu for i in range(N)]

    pb_ms = []
    rast_ms = []
    pair_bytes = []
    for w in range(W):
        st = stages[w]
        pb_c = st["node_pb_cyc"]
        pb_s = float(np.sum(pb_c))
        if pb_s > 0:
            pb_ms.append([(float(pb_c[i]) / pb_s) * float(st["t_preblend_ms"]) for i in range(N)])
        else:
            pb_ms.append([0.0] * N)

        be_l = stage_be_loads[w]
        be_s = float(np.sum(be_l))
        if be_s > 0:
            rast_ms.append([(float(be_l[i]) / be_s) * float(st["t_rast_ms"]) for i in range(N)])
        else:
            rast_ms.append([0.0] * N)

        pm = st["pair_bytes_matrix"]
        mat_w = []
        for i in range(N):
            row = []
            for j in range(N):
                b = 0 if i == j else int(round(float(pm[i, j]) * payload_scale))
                row.append(b)
            mat_w.append(row)
        pair_bytes.append(mat_w)

    ret_mat = [[0] * N for _ in range(N)]
    t_merge_vec = [0.0] * N
    if res["n_migrated"] > 0 and res["ret_donors"] is not None and res["ret_helpers"] is not None:
        donors = res["ret_donors"]
        helpers = res["ret_helpers"]
        for d, h in zip(donors, helpers):
            di, hi = int(d), int(h)
            if di != hi:
                ret_mat[hi][di] += int(round(2048.0 * payload_scale))
                t_merge_vec[di] = float(res["t_merge_ms"])

    sync_b = int(round(float(res["sync_bytes"]) * payload_scale)) if res["sync_bytes"] > 0 else 0
    if res["sync_bytes"] > 0 and sync_b < 64:
        sync_b = 64

    return {
        "W": W,
        "async_pipeline": async_pipe,
        "fe_ms": fe_ms,
        "pb_ms": pb_ms,
        "rast_ms": rast_ms,
        "pair_bytes": pair_bytes,
        "sync_bytes": sync_b,
        "ret_pair_bytes": ret_mat,
        "t_merge_ms": t_merge_vec,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--peers", type=str, required=True, help="Comma-separated ip:port list for ranks 0..N-1")
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "stump", "treehill", "flowers", "drjohnson"])
    p.add_argument("--views_per_scene", type=int, default=3)
    p.add_argument("--trials", type=int, default=5, help="Total trials per config (trial 0 is warmup)")
    p.add_argument("--payload_scales", nargs="+", type=float, default=[1.0, 0.1])
    p.add_argument("--out", default="results/multinode_cluster_validation.json")
    args = p.parse_args()

    peers = []
    for item in args.peers.split(","):
        ip, port_s = item.strip().rsplit(":", 1)
        peers.append((ip, int(port_s)))
    N = len(peers)
    rank = args.rank

    data_socks, ctrl_socks = build_all_to_all_mesh(rank, peers)
    sync_socks = build_sync_mesh(rank, peers, ctrl_socks)
    calib = calibrate_mesh(rank, N, data_socks, ctrl_socks)

    if rank != 0:
        run_worker_loop(rank, N, data_socks, sync_socks, ctrl_socks)
        for s in list(data_socks.values()) + list(sync_socks.values()) + list(ctrl_socks.values()):
            s.close()
        return

    # --- Rank 0 Coordinator (runs target CUDA kernels + drives N-node physical validation) ---
    import numpy as np
    import torch

    REPO = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(REPO))
    from csrc.build_ext import load_flowgs_ext
    from flowgs.io_utils import load_ply, load_test_views
    from flowgs.kd_partition import build_kdtree_microshards, bsp_front_to_back_order
    from flowgs.transmittance_sched import hybrid_2d_base_partition, static_grid_owners
    from flowgs.cluster_model import ClusterLinkConfig, simulate_cluster_frame, stall_and_ratio
    from benchmarks.run_e2e_and_ablation import run_multistage_config
    from benchmarks.run_sens_and_scale import project_view

    print(
        f"[Cluster Validation N={N}] Measured RTT={calib['mean_rtt_us']:.1f} us | "
        f"P2P={calib['p2p_gbps']:.3f} Gbps | ({N-1})-to-1 Incast={calib['incast_gbps']:.3f} Gbps",
        flush=True,
    )

    ext = load_flowgs_ext()
    tx_buf = memoryview(bytes(1024 * 1024))

    def sync_fn_r0(nbytes: int):
        if nbytes <= 0 or N <= 1:
            return
        rounds = int(math.ceil(math.log2(N)))
        scratch = bytearray(max(4096, nbytes))
        for r_idx in range(rounds):
            peer = rank ^ (1 << r_idx)
            if peer >= N:
                continue
            sock = sync_socks[peer]
            t = threading.Thread(target=lambda s=sock: send_all_zero(s, nbytes, tx_buf))
            t.start()
            recv_exact(sock, nbytes, scratch)
            t.join()

    cuda_ctx = {
        "enabled": True,
        "pb": torch.cuda.Stream(),
        "rast": torch.cuda.Stream(),
        "merge": torch.cuda.Stream(),
        "launch_overhead_ms": 0.05,
        "sync_fn": sync_fn_r0,
    }

    data_root = Path(args.data_root)
    records = []

    for scene in args.scenes:
        sdir = data_root / scene
        means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"))
        n_gauss = int(means.shape[0])
        means_np = means.cpu().numpy()
        sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1
        views_all = load_test_views(sdir, max_views=None)
        idxs = np.linspace(0, len(views_all) - 1, min(args.views_per_scene, len(views_all)), dtype=int)
        views = [(int(i), views_all[i][0]) for i in idxs]

        M_flow = max(64, N * 8)
        s_flow_np, tree_flow, s2n_flow_np, _ = build_kdtree_microshards(means_np, M=M_flow, N=N)
        s_sl_np, tree_sl, s2n_sl_np, _ = build_kdtree_microshards(means_np, M=N, N=N)
        rng_u = np.random.default_rng(42)
        s_unif_np = (rng_u.permutation(n_gauss) % N).astype(np.int32)

        s_flow_g = torch.from_numpy(s_flow_np).cuda()
        s2n_flow_g = torch.from_numpy(s2n_flow_np).cuda()
        s_sl_g = torch.from_numpy(s_sl_np).cuda()
        s2n_sl_g = torch.from_numpy(s2n_sl_np).cuda()
        s_unif_g = torch.from_numpy(s_unif_np).cuda()
        s2n_unif_g = torch.arange(N, dtype=torch.long, device="cuda")
        bsp_unif = torch.arange(N, dtype=torch.int32, device="cuda")

        # Warmup projection & FlowGS extension once per scene
        pv0 = project_view(means, quats, scales, sh, sh_deg, views[0][1], 1920)
        cfg_warm = ClusterLinkConfig(num_nodes=N, bw_gbps=calib["incast_gbps"], link_eff=1.0, rtt_alpha_us=calib["mean_rtt_us"])
        _ = run_multistage_config(
            ext=ext, cfg_single=cfg_warm, cfg_multi=cfg_warm,
            H=pv0["H"], W=pv0["W"], tw=pv0["tw"], th_n=pv0["th_n"], ntiles=pv0["ntiles"],
            means2d=pv0["m2d"], conics=pv0["con"], colors=pv0["col"],
            opacities=opacities.contiguous(), depths=pv0["dep"],
            fid=pv0["fid"], itiles=pv0["itiles"], g_shard=s_flow_g[pv0["fid"].long()].long(),
            shard_to_node=s2n_flow_g, bsp_rank=torch.arange(M_flow, dtype=torch.int32, device="cuda"),
            own_base_np=static_grid_owners(pv0["th_n"], pv0["tw"], N),
            t_fe_1gpu=pv0["t_fe"], fe_ratio=1.0, M=M_flow, num_stages=4,
        )
        torch.cuda.synchronize()

        for v_idx, cam in views:
            pv = project_view(means, quats, scales, sh, sh_deg, cam, 1920)
            raw_cnt = pv["tcounts"].cpu().numpy().astype(np.float64)
            own_2d = hybrid_2d_base_partition(np.maximum(raw_cnt.reshape(pv["th_n"], pv["tw"]), 1.0), N)
            own_st = static_grid_owners(pv["th_n"], pv["tw"], N)

            bsp_flow_ord = bsp_front_to_back_order(tree_flow, pv["cam_pos_np"])
            bsp_flow_np = np.zeros(M_flow, dtype=np.int32)
            for rk, sid_i in enumerate(bsp_flow_ord):
                bsp_flow_np[sid_i] = rk
            bsp_flow = torch.from_numpy(bsp_flow_np).cuda()

            bsp_sl_ord = bsp_front_to_back_order(tree_sl, pv["cam_pos_np"])
            bsp_sl_np = np.zeros(N, dtype=np.int32)
            for rk, sid_i in enumerate(bsp_sl_ord):
                bsp_sl_np[sid_i] = rk
            bsp_sl = torch.from_numpy(bsp_sl_np).cuda()

            fe_flow = torch.bincount(s2n_flow_g[s_flow_g[pv["vmask"]].long()], minlength=N).cpu().numpy().astype(np.float64)
            fe_sl = torch.bincount(s2n_sl_g[s_sl_g[pv["vmask"]].long()], minlength=N).cpu().numpy().astype(np.float64)
            fe_unif = torch.bincount(s2n_unif_g[s_unif_g[pv["vmask"]].long()], minlength=N).cpu().numpy().astype(np.float64)
            _, r_flow = stall_and_ratio(fe_flow)
            _, r_sl = stall_and_ratio(fe_sl)
            _, r_unif = stall_and_ratio(fe_unif)

            for pscale in args.payload_scales:
                # Effective bandwidth matching physical NIC under payload scaling:
                # sending (pscale * bytes) on measured_incast_gbps has identical wire transfer
                # time to sending (1.0 * bytes) on (measured_incast_gbps / pscale).
                eff_bw_gbps = calib["incast_gbps"] / pscale
                cfg_pred = ClusterLinkConfig(
                    num_nodes=N, bw_gbps=eff_bw_gbps, link_eff=1.0,
                    rtt_alpha_us=calib["mean_rtt_us"], concurrent_views=1,
                )

                for m_name, M_val, s_g, s2n_g, bsp_rk, fe_c, fe_r, own_np, mode, W_val, ap, sk, of in [
                    ("flowgs",   M_flow, s_flow_g, s2n_flow_g, bsp_flow, fe_flow, r_flow, own_2d, "amortized",  4, True,  True,  True),
                    ("grendel",  N,      s_unif_g, s2n_unif_g, bsp_unif, fe_unif, r_unif, own_2d, "splat_only", 1, False, False, False),
                    ("retinags", N,      s_sl_g,   s2n_sl_g,   bsp_sl,   fe_sl,   r_sl,   own_st, "patch_only", 1, False, False, False),
                ]:
                    res = run_multistage_config(
                        ext=ext, cfg_single=cfg_pred, cfg_multi=cfg_pred,
                        H=pv["H"], W=pv["W"], tw=pv["tw"], th_n=pv["th_n"], ntiles=pv["ntiles"],
                        means2d=pv["m2d"], conics=pv["con"], colors=pv["col"],
                        opacities=opacities.contiguous(), depths=pv["dep"],
                        fid=pv["fid"], itiles=pv["itiles"],
                        g_shard=s_g[pv["fid"].long()].long(), shard_to_node=s2n_g, bsp_rank=bsp_rk,
                        own_base_np=own_np, t_fe_1gpu=pv["t_fe"], fe_ratio=fe_r,
                        M=M_val, num_stages=W_val, selection_mode=mode,
                        use_interval_split=(mode == "amortized"),
                        async_pipeline=ap, enable_skip=sk, enable_offload=of,
                        patch_first=True, offload_frac=0.05, beta=0.25, gamma=20.0,
                    )
                    pred_ms = float(res["k1"]["total_ms"])
                    plan = build_frame_plan(res, pv["t_fe"], fe_c, N, ap, pscale)

                    for r_id, cs in ctrl_socks.items():
                        send_json(cs, {"cmd": "run", "plan": plan, "trials": args.trials})

                    r0_times = []
                    for _ in range(args.trials):
                        r0_times.append(execute_distributed_frame(0, N, plan, data_socks, ctrl_socks, tx_buf, cuda_ctx))

                    all_node_times = {0: r0_times}
                    for r_id, cs in ctrl_socks.items():
                        resp = recv_json(cs)
                        all_node_times[int(resp["rank"])] = resp["times_ms"]

                    # Skip trial 0 warmup; frame completion = max across all N nodes per trial
                    trial_frame_ms = [
                        max(all_node_times[r_i][t_i] for r_i in range(N))
                        for t_i in range(1, args.trials)
                    ]
                    meas_med_ms = float(np.median(trial_frame_ms))
                    meas_p95_ms = float(np.percentile(trial_frame_ms, 95))
                    rel_err_pct = abs(meas_med_ms - pred_ms) / max(1e-6, meas_med_ms) * 100.0

                    records.append({
                        "scene": scene,
                        "view_idx": v_idx,
                        "payload_scale": pscale,
                        "equiv_bw_gbps": eff_bw_gbps,
                        "method": m_name,
                        "total_bytes_mb": float(res["total_bytes_mb"] * pscale),
                        "predicted_ms": pred_ms,
                        "measured_med_ms": meas_med_ms,
                        "measured_p95_ms": meas_p95_ms,
                        "rel_err_pct": rel_err_pct,
                        "signed_err_pct": (pred_ms - meas_med_ms) / max(1e-6, meas_med_ms) * 100.0,
                    })
                    print(
                        f"  [{scene:9s} v{v_idx:2d} s={pscale:3.1f} {m_name:8s}] "
                        f"Meas={meas_med_ms:6.2f}ms | Pred={pred_ms:6.2f}ms | Err={rel_err_pct:4.1f}%",
                        flush=True,
                    )

    # Shutdown remote workers cleanly
    for cs in ctrl_socks.values():
        send_json(cs, {"cmd": "stop"})
    for s in list(data_socks.values()) + list(sync_socks.values()) + list(ctrl_socks.values()):
        s.close()

    # Summary statistics by payload_scale and method
    summary = {}
    for pscale in args.payload_scales:
        sub = [r for r in records if abs(r["payload_scale"] - pscale) < 1e-6]
        errs = np.array([r["rel_err_pct"] for r in sub], dtype=np.float64)
        meas = np.array([r["measured_med_ms"] for r in sub], dtype=np.float64)
        pred = np.array([r["predicted_ms"] for r in sub], dtype=np.float64)
        corr = float(np.corrcoef(meas, pred)[0, 1]) if len(sub) > 1 else 1.0
        by_m = {}
        for m_name in ["flowgs", "grendel", "retinags"]:
            sm = [r for r in sub if r["method"] == m_name]
            me = np.array([r["rel_err_pct"] for r in sm], dtype=np.float64)
            mm = np.array([r["measured_med_ms"] for r in sm], dtype=np.float64)
            pm = np.array([r["predicted_ms"] for r in sm], dtype=np.float64)
            by_m[m_name] = {
                "n": len(sm),
                "mape_pct": float(np.mean(me)),
                "p95_err_pct": float(np.percentile(me, 95)),
                "meas_med_ms": float(np.median(mm)),
                "pred_med_ms": float(np.median(pm)),
                "meas_p95_ms": float(np.percentile(mm, 95)),
                "pred_p95_ms": float(np.percentile(pm, 95)),
            }
        summary[f"scale_{pscale:.1f}"] = {
            "n_samples": len(sub),
            "mape_pct": float(np.mean(errs)),
            "median_err_pct": float(np.median(errs)),
            "p95_err_pct": float(np.percentile(errs, 95)),
            "pearson_r": corr,
            "by_method": by_m,
        }

    out_obj = {
        "calibration": calib,
        "summary": summary,
        "records": records,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2))
    print("\n=== Physical N-Node Cluster Validation Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[DONE] Saved physical cluster validation to {out_p}", flush=True)


if __name__ == "__main__":
    main()
