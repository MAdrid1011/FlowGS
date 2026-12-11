#!/usr/bin/env python3
"""
Live Multi-Board Jetson Network Calibration & Associative Merge Verification (orin64 <-> orin32).

1) Measures real TCP/IP RTT startup latency alpha (us) and effective link throughput across
   FlowGS payload sizes (2 KB sync/return patch, 16 KB, 64 KB, 256 KB, 1 MB, 4 MB).
2) Executes a real cross-board associative far-patch offload round-trip:
   - Peer (orin32 / server) renders/packs a 2 KB FP16 far patch (C_far, T_far) for a tile
     and sends it over Ethernet to Donor (orin64 / client).
   - Donor (orin64 / client) merges the received 2 KB FP16 patch with its local GPU HBM
     (C_0, T_0) via FlowGS CUDA `launch_associative_merge` and verifies exact numerical equivalence.
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import sys
import time
from pathlib import Path
import numpy as np


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(mv[got:], n - got)
        if r == 0:
            raise EOFError("Socket closed early")
        got += r
    return bytes(buf)


def run_server(host: str, port: int):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(1)
    print(f"[Server] Listening on {host}:{port}", flush=True)
    conn, addr = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print(f"[Server] Connected from {addr}", flush=True)
    try:
        while True:
            hdr = recv_exact(conn, 8)
            op, nbytes = struct.unpack("<II", hdr)
            if op == 0:  # Ping-pong RTT echo
                payload = recv_exact(conn, nbytes)
                conn.sendall(payload)
            elif op == 1:  # Associative far-patch test: receive seed, synthesize FP16 2KB patch, return
                seed = struct.unpack("<I", recv_exact(conn, 4))[0]
                rng = np.random.default_rng(seed)
                c_far = rng.uniform(0.0, 0.5, size=(256, 3)).astype(np.float16)
                t_far = rng.uniform(0.1, 0.9, size=(256, 1)).astype(np.float16)
                patch = np.concatenate([c_far, t_far], axis=1)  # [256, 4] FP16 = 2048 B
                conn.sendall(patch.tobytes())
            elif op == 99:
                break
    finally:
        conn.close()
        srv.close()
    print("[Server] Done.", flush=True)


def run_client(server_ip: str, port: int, out_json: Path):
    import torch
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from csrc.build_ext import load_flowgs_ext

    ext = load_flowgs_ext()
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.connect((server_ip, port))

    sizes = [64, 2048, 16384, 65536, 262144, 1048576, 4194304]
    records = []
    for sz in sizes:
        payload = bytes(sz)
        iters = 80 if sz <= 16384 else (20 if sz <= 262144 else 8)
        # Warmup
        for _ in range(3):
            sock.sendall(struct.pack("<II", 0, sz) + payload)
            _ = recv_exact(sock, sz)
        rtts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            sock.sendall(struct.pack("<II", 0, sz) + payload)
            _ = recv_exact(sock, sz)
            rtts.append((time.perf_counter() - t0) * 1e6)
        med_us = float(np.median(rtts))
        one_way_us = med_us * 0.5
        gbps = (sz * 8.0) / (one_way_us * 1e-6) / 1e9
        records.append({
            "bytes": sz,
            "rtt_median_us": med_us,
            "rtt_p95_us": float(np.percentile(rtts, 95)),
            "one_way_us": one_way_us,
            "eff_gbps": gbps,
        })
        print(f"  [Net] {sz:8d} B | RTT_med={med_us:8.1f} us | 1-way={one_way_us:7.1f} us | eff={gbps:.3f} Gbps", flush=True)

    # Cross-board 2 KB FP16 associative merge functional verification
    seed = 2026
    t0 = time.perf_counter()
    sock.sendall(struct.pack("<II", 1, 4) + struct.pack("<I", seed))
    raw_patch = recv_exact(sock, 2048)
    patch_net_us = (time.perf_counter() - t0) * 1e6
    sock.sendall(struct.pack("<II", 99, 0))
    sock.close()

    patch_np = np.frombuffer(raw_patch, dtype=np.float16).reshape(1, 256, 4).copy()
    patch_gpu = torch.from_numpy(patch_np).cuda()

    rng = np.random.default_rng(7)
    H, W = 32, 32
    state_np = rng.uniform(0.1, 0.8, size=(H, W, 4)).astype(np.float32)
    state_gpu = torch.from_numpy(state_np).cuda()
    out_rgb = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
    mig_ids = torch.tensor([1], dtype=torch.int32, device="cuda")  # tile (tx=1, ty=0)

    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    ev0.record()
    ext.launch_associative_merge(H, W, W // 16, mig_ids, patch_gpu, state_gpu, out_rgb)
    ev1.record()
    torch.cuda.synchronize()
    merge_us = float(ev0.elapsed_time(ev1) * 1000.0)

    # CPU FP32 reference check on tile (tx=1, ty=0) -> rows 0..15, cols 16..31
    c0_ref = state_np[0:16, 16:32, 0:3]
    t0_ref = state_np[0:16, 16:32, 3:4]
    pf = patch_np[0].reshape(16, 16, 4).astype(np.float32)
    c_ref = c0_ref + t0_ref * pf[:, :, 0:3]
    t_ref = t0_ref[:, :, 0] * pf[:, :, 3]
    c_got = out_rgb[0:16, 16:32].cpu().numpy()
    t_got = state_gpu[0:16, 16:32, 3].cpu().numpy()
    max_err_c = float(np.max(np.abs(c_ref - c_got)))
    max_err_t = float(np.max(np.abs(t_ref - t_got)))

    summary = {
        "server_ip": server_ip,
        "rtt_alpha_us_64B": records[0]["rtt_median_us"],
        "rtt_2KB_us": records[1]["rtt_median_us"],
        "measured_records": records,
        "cross_board_patch_roundtrip_us": patch_net_us,
        "cuda_associative_merge_1tile_us": merge_us,
        "associative_merge_max_rgb_err": max_err_c,
        "associative_merge_max_T_err": max_err_t,
        "verified_exact": bool(max_err_c < 1e-5 and max_err_t < 1e-5),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"[Verify] Cross-board 2KB merge: max_rgb_err={max_err_c:.2e}, max_T_err={max_err_t:.2e}, "
          f"merge_us={merge_us:.1f} us, alpha_64B={records[0]['rtt_median_us']:.1f} us -> saved {out_json}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--role", choices=["server", "client"], required=True)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=29580)
    p.add_argument("--out", default="results/multinode_net_calib.json")
    args = p.parse_args()
    if args.role == "server":
        run_server(args.host, args.port)
    else:
        run_client(args.host, args.port, Path(args.out))


if __name__ == "__main__":
    main()
