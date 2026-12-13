#!/usr/bin/env python3
"""Export Golden-Ratio CSVs for Sec. 6.4 Scalability (Fig. 13-14) and Sec. 6.5 Sensitivity (Fig. 15-17)."""
from __future__ import annotations

import os
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("FLOWGS_RESULTS_DIR", ROOT / "results"))
SENS_JSON = RESULTS / "sens_and_scale.json"
GAUSS_JSON = RESULTS / "scale_gauss.json"
CSV_DIR = RESULTS / "csv"
CSV_DIR.mkdir(parents=True, exist_ok=True)

SCENES = [
    ("bicycle", "(a) Bicycle"),
    ("garden", "(b) Garden"),
    ("drjohnson", "(c) DrJohnson"),
]
SCENE_KEYS = ["bicycle", "garden", "drjohnson"]
METHODS = [("retinags", "RetinaGS"), ("grendel", "Grendel Count-2D"), ("flowgs", "FlowGS")]


def write_csv(path: Path, rows: list[list[str]]) -> None:
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def main() -> None:
    d = json.loads(SENS_JSON.read_text())
    gauss = json.loads(GAUSS_JSON.read_text())
    sources = [d, gauss]
    for filename in ("overhead_scaling.json", "e2e_and_ablation.json"):
        path = RESULTS / filename
        if path.exists():
            sources.append(json.loads(path.read_text()))
    if (not d.get("runtime_sha256") or any(x.get("schema") != "flowgs-distributed-v2"
            or x.get("runtime_sha256") != d["runtime_sha256"] for x in sources)):
        raise ValueError("Refusing to combine legacy or mismatched runtime measurements")
    dg = gauss["scale_gauss"]

    # ── Fig. 13: Hardware & Interconnect Scalability (per-scene two-level x-axis) ─
    scene_disp = [("bicycle", "Bicycle"), ("garden", "Garden"), ("drjohnson", "DrJohnson")]

    rows_13a = [
        ["group", "label", "major_group", "minor_group", "FPS"],
        ["__caption__", "", "", "", "(a) Cluster Strong Scaling"],
        ["__hline__", "60", "60 FPS SLO", "left", ""],
    ]
    for sc, sdisp in scene_disp:
        for n_str in ["4", "8", "16", "32"]:
            if sc not in d.get("scale_N", {}) or n_str not in d["scale_N"][sc]:
                continue
            for mk, mdisp in METHODS:
                fps = 1000.0 / d["scale_N"][sc][n_str][mk]["k1_med_ms"]
                rows_13a.append([f"{sdisp}-{n_str}", mdisp, sdisp, n_str, f"{fps:.2f}"])
    write_csv(CSV_DIR / "fig13a_scale_N.csv", rows_13a)

    rows_13b = [
        ["group", "label", "major_group", "minor_group", "Latency (ms)"],
        ["__caption__", "", "", "", "(b) Network Bandwidth Scaling"],
        ["__hline__", "16.67", "60 FPS", "right", ""],
    ]
    for sc, sdisp in scene_disp:
        for bw_str in ["5", "10", "25", "40"]:
            if sc not in d.get("scale_bw", {}) or bw_str not in d["scale_bw"][sc]:
                continue
            for mk, mdisp in METHODS:
                ms = d["scale_bw"][sc][bw_str][mk]["k1_med_ms"]
                rows_13b.append([f"{sdisp}-{bw_str}", mdisp, sdisp, f"{bw_str}G", f"{ms:.2f}"])
    write_csv(CSV_DIR / "fig13b_scale_bw.csv", rows_13b)

    # ── Fig. 14: Workload Scalability (per-scene two-level x-axis + Traffic line) ─
    rows_14a = [
        ["group", "label", "major_group", "minor_group", "Latency (ms)"],
        ["__caption__", "", "", "", "(a) Scene-Scale Gaussian Scaling"],
    ]
    rows_14a_line = [
        ["group", "label", "Traffic (MB)"],
    ]
    for sc, sdisp in scene_disp:
        for fk, xdisp in [("1x", "1×"), ("2x", "2×"), ("4x", "4×"), ("8x", "8×")]:
            for mk, mdisp in METHODS:
                ms = dg[sc][fk][mk]["k1_med_ms"]
                rows_14a.append([f"{sdisp}-{fk}", mdisp, sdisp, xdisp, f"{ms:.2f}"])
            fmb = dg[sc][fk]["flowgs"]["mb_mean"]
            rows_14a_line.append([f"{sdisp}-{fk}", "FlowGS Traffic", f"{fmb:.2f}"])
    write_csv(CSV_DIR / "fig14a_scale_gauss.csv", rows_14a)
    write_csv(CSV_DIR / "fig14a_scale_gauss_mb.csv", rows_14a_line)

    rows_14b = [
        ["group", "label", "major_group", "minor_group", "Latency (ms)"],
        ["__caption__", "", "", "", "(b) Output Resolution Scaling"],
        ["__hline__", "16.67", "60 FPS", "left", ""],
    ]
    rows_14b_line = [
        ["group", "label", "Traffic (MB)"],
    ]
    for sc, sdisp in scene_disp:
        for rk, rdisp in [("1280", "HD"), ("1920", "1K"), ("2560", "2K"), ("3840", "4K")]:
            for mk, mdisp in METHODS:
                ms = d["scale_res"][sc][rk][mk]["k1_med_ms"]
                rows_14b.append([f"{sdisp}-{rk}", mdisp, sdisp, rdisp, f"{ms:.2f}"])
            fmb = d["scale_res"][sc][rk]["flowgs"]["mb_mean"]
            rows_14b_line.append([f"{sdisp}-{rk}", "FlowGS Traffic", f"{fmb:.2f}"])
    write_csv(CSV_DIR / "fig14b_scale_res.csv", rows_14b)
    write_csv(CSV_DIR / "fig14b_scale_res_mb.csv", rows_14b_line)

    # ── Fig. 15: Micro-Shard Granularity M (discrete, no interp) ──────────────
    for sc, cap in SCENES:
        rows = [
            ["group", "x", "Med. Latency (ms)", "Traffic (MB)"],
            ["__xlabel__", "Micro-Shards (M)", "", ""],
            ["__caption__", "", cap, ""],
        ]
        for m in ["16", "64", "128", "256", "512"]:
            v = d["sens_M"][sc][m]
            rows.append(["", m, f"{v['k1_med_ms']:.2f}", f"{v['mb_mean']:.2f}"])
        write_csv(CSV_DIR / f"fig15_sens_M_{sc}.csv", rows)

    # ── Fig. 16: Depth-Stage Count W (discrete, no interp) ────────────────────
    for sc, cap in SCENES:
        base_mb = d["sens_W"][sc]["1"]["mb_mean"]
        rows = [
            ["group", "x", "Med. Latency (ms)", "Norm. Traffic"],
            ["__xlabel__", "Depth Stages (W)", "", ""],
            ["__caption__", "", cap, ""],
        ]
        for w in ["1", "2", "3", "4", "6"]:
            v = d["sens_W"][sc][w]
            rows.append(["", w, f"{v['k1_med_ms']:.2f}", f"{v['mb_mean'] / base_mb:.3f}"])
        write_csv(CSV_DIR / f"fig16_sens_W_{sc}.csv", rows)

    # ── Fig. 17: Offload Budget (continuous -> enable __interp__,,5,) ─────────
    for sc, cap in SCENES:
        base_mb = d["sens_offload"][sc]["0.00"]["mb_mean"]
        rows = [
            ["group", "x", "P95 Latency (ms)", "Extra Traffic (%)"],
            ["__xlabel__", "Offload Budget (%)", "", ""],
            ["__caption__", "", cap, ""],
            ["__interp__", "", "5", ""],
        ]
        for fk, xdisp in [("0.00", "0"), ("0.02", "2"), ("0.05", "5"), ("0.10", "10"), ("0.20", "20")]:
            v = d["sens_offload"][sc][fk]
            ex_pct = (v["mb_mean"] / base_mb - 1.0) * 100.0
            rows.append(["", xdisp, f"{v['k1_p95_ms']:.2f}", f"{ex_pct:.2f}"])
        write_csv(CSV_DIR / f"fig17_sens_offload_{sc}.csv", rows)

    # ── Fig. 18: System Overhead Scaling (3-scene single-axis + asymptote) ────
    oh_json = RESULTS / "overhead_scaling.json"
    if oh_json.exists():
        do = json.loads(oh_json.read_text())
        rows_18a = [
            ["group", "x", "Memory (MB)"],
            ["__xlabel__", "Nodes (N)", ""],
            ["__caption__", "", "(a) Node Memory"],
            ["__xscale__", "linear", ""],
        ]
        for sk, sdisp in scene_disp:
            for n in ["4", "8", "16", "32"]:
                if sk in do.get("mem_N", {}) and n in do["mem_N"][sk]:
                    rows_18a.append([sdisp, n, f"{do['mem_N'][sk][n]['total_mb']:.2f}"])
        avail_m = [do["mem_N"][sk] for sk, _ in scene_disp if sk in do.get("mem_N", {}) and do["mem_N"][sk]]
        if avail_m:
            first_n = next(iter(avail_m[0].keys()))
            floor_mb = float(np.mean([m[first_n]["state_mb"] for m in avail_m if first_n in m]))
            avg_full_mb = float(np.mean([m[first_n]["shard_mb"] * float(first_n) for m in avail_m if first_n in m]))
            for n_i, n in [(4, "4"), (8, "8"), (16, "16"), (32, "32")]:
                rows_18a.append(["Asymptote", n, f"{avg_full_mb / n_i + floor_mb:.2f}"])
        write_csv(CSV_DIR / "fig18a_oh_mem.csv", rows_18a)

        rows_18b = [
            ["group", "x", "Ctrl+Merge (µs)"],
            ["__xlabel__", "Nodes (N)", ""],
            ["__caption__", "", "(b) Synthetic Control and Local Merge"],
            ["__xscale__", "linear", ""],
        ]
        for sk, sdisp in scene_disp:
            for n in ["4", "8", "16", "32"]:
                if sk in do.get("ctrl_N", {}) and n in do["ctrl_N"][sk]:
                    rows_18b.append([sdisp, n, f"{do['ctrl_N'][sk][n]:.2f}"])
        for n_i, n in [(4, "4"), (8, "8"), (16, "16"), (32, "32")]:
            rows_18b.append(["Asymptote", n, f"{25.0 * np.log2(n_i) + 60.0:.2f}"])
        write_csv(CSV_DIR / "fig18b_oh_ctrl.csv", rows_18b)

        rows_18c = [
            ["group", "x", "Build Time (s)"],
            ["__xlabel__", "Scene Scale", ""],
            ["__caption__", "", "(c) Offline Build"],
            ["__xscale__", "linear", ""],
        ]
        for sk, sdisp in scene_disp:
            for fk, xdisp in [("2x", "2×"), ("4x", "4×"), ("6x", "6×"), ("8x", "8×")]:
                rows_18c.append([sdisp, xdisp, f"{do['kd_scale'][sk][fk]['kd_s']:.3f}"])
        base_2x = float(np.mean([do["kd_scale"][sk]["2x"]["kd_s"] for sk, _ in scene_disp]))
        for mult, xdisp in [(1, "2×"), (2, "4×"), (3, "6×"), (4, "8×")]:
            rows_18c.append(["Asymptote", xdisp, f"{base_2x * mult:.3f}"])
        write_csv(CSV_DIR / "fig18c_oh_kd.csv", rows_18c)

    print("Exported all Fig. 13-18 CSVs to", CSV_DIR)


if __name__ == "__main__":
    main()
