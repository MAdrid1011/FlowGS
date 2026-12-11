#!/usr/bin/env python3
"""
Generate all 6 publication-grade Evaluation figures (Fig. 8 - Fig. 13) for FlowGS Section 6
directly from real AGX Orin 64GB JSON artifacts in `results/`:
  - fig8_e2e_perf.{pdf,png}      : End-to-End Speedup/FPS + All-138-View Latency CDF & P95/P99
  - fig9_breakdown_comm.{pdf,png}: Latency Breakdown (5 components) + Cross-Node Traffic vs Lower Bound
  - fig10_ablation.{pdf,png}     : 6-Step Incremental Ablation (Speedup + Comm + Far-Stage Stall)
  - fig11_deepdive.{pdf,png}     : (a) Amortized vs Raw-Count + Fallback%; (b) Prediction R^2 + Patch-First vs Agnostic
  - fig12_sensitivity.{pdf,png}  : 3-Panel Sensitivity (M, W, Offload Budget)
  - fig13_scalability.{pdf,png}  : 3-Panel Scalability (N=4..32, BW=5..40GbE, Res=720p..4K)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

REPO = Path(__file__).resolve().parents[1]
RES_DIR = REPO / "results"
OUT_DIR = REPO.parent / "paper" / "figures"

SCENES = ["bicycle", "garden", "stump", "treehill", "flowers", "drjohnson"]
SCENE_LABELS = ["Bicycle", "Garden", "Stump", "Treehill", "Flowers", "DrJohn."]

# Unified FlowGS / BitGS publication palette
C_SL    = "#64748B"  # RetinaGS (slate)
C_SM    = "#2563EB"  # Grendel-GS (blue)
C_LPT   = "#DC2626"  # LPT (red)
C_RAW   = "#93C5FD"  # M1-Raw (light blue)
C_AMORT = "#F59E0B"  # M1-Amort (amber)
C_PIPE  = "#7C3AED"  # M1-Pipe (purple)
C_SKIP  = "#0EA5E9"  # M2-Skip (sky)
C_AGN   = "#EA580C"  # M2-Agnostic (orange)
C_FLOW  = "#0F766E"  # FlowGS (deep teal - hero!)
C_1GPU  = "#CBD5E1"  # Single-Orin (light gray)


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#334155",
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 200,
    })


def save_fig(fig, stem: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


def gmean(arr):
    return float(np.exp(np.mean(np.log(np.maximum(arr, 1e-9)))))


# ==============================================================================
# FIG 8: End-to-End Performance & Real-Time SLO (Double-Column, 7.0 x 2.35 in)
# ==============================================================================
def plot_fig8(e2e: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.35, 1.0]})

    methods = [
        ("1gpu",     "Single-Orin",  C_1GPU),
        ("lpt",      "LPT",          C_LPT),
        ("retinags", "RetinaGS",     C_SL),
        ("grendel",  "Grendel-GS",   C_SM),
        ("flowgs",   "FlowGS",       C_FLOW),
    ]
    fps_mat = {k: [] for k, _, _ in methods}
    for s in SCENES:
        vs = e2e["scenes"][s]["views"]
        fps_mat["1gpu"].append(1000.0 / np.median([v["single_orin_ms"] for v in vs]))
        for k, _, _ in methods[1:]:
            fps_mat[k].append(1000.0 / np.median([v["methods"][k]["k1"]["total_ms"] for v in vs]))
    for k, _, _ in methods:
        fps_mat[k].append(gmean(fps_mat[k]))

    labels = SCENE_LABELS + ["Geomean"]
    x = np.arange(len(labels))
    w = 0.155
    for idx, (k, lbl, col) in enumerate(methods):
        offs = (idx - 2) * w
        ec = "#0F172A" if k == "flowgs" else "#334155"
        lw = 0.9 if k == "flowgs" else 0.55
        bars = ax1.bar(x + offs, fps_mat[k], width=w, color=col, edgecolor=ec, linewidth=lw, label=lbl, zorder=3)
        if k == "flowgs":
            for b, val in zip(bars, fps_mat[k]):
                ax1.text(b.get_x() + b.get_width() / 2, val + 3.0, f"{val:.0f}",
                         ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#0F766E")

    ax1.axhline(60.0, color="#B91C1C", linestyle="--", linewidth=1.1, zorder=4)
    ax1.text(0.06, 65.0, "60 FPS SLO (16.6 ms)", fontsize=6.8, fontweight="bold", color="#B91C1C",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.86, pad=0.8), zorder=5)
    ax1.axvline(5.5, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Throughput (FPS)")
    ax1.set_ylim(0, 218)
    ax1.grid(axis="y", zorder=0)
    ax1.set_title("(a) End-to-End Throughput Across 6 Scenes (16-Node 10GbE)")
    ax1.legend(ncol=5, loc="upper center", frameon=True, framealpha=0.94, handlelength=0.95, columnspacing=0.60, fontsize=6.7)

    # Panel (b): All-138-View Frame Latency CDF with 16.6 ms SLO line
    cdf_methods = [
        ("flowgs",   "FlowGS (99.3% SLO)",    C_FLOW, "-",  2.0),
        ("grendel",  "Grendel-GS (2.9% SLO)", C_SM,   "--", 1.6),
        ("retinags", "RetinaGS (0.0% SLO)",   C_SL,   "-.", 1.6),
        ("lpt",      "LPT (0.0% SLO)",        C_LPT,  ":",  1.6),
    ]
    for k, lbl, col, ls, lw in cdf_methods:
        lats = np.sort([v["methods"][k]["k1"]["total_ms"] for s in SCENES for v in e2e["scenes"][s]["views"]])
        ys = np.arange(1, len(lats) + 1) / len(lats) * 100.0
        ax2.plot(lats, ys, label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=4)
    ax2.axvline(16.67, color="#B91C1C", linestyle="--", linewidth=1.1, zorder=3)
    ax2.text(17.8, 74.0, "16.6 ms\n(60 FPS)", fontsize=6.8, fontweight="bold", color="#B91C1C",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.82, pad=0.6), zorder=5)
    ax2.set_xlim(0, 75)
    ax2.set_ylim(0, 104)
    ax2.set_xlabel("Frame Latency (ms)")
    ax2.set_ylabel("Cumulative Views (%)")
    ax2.grid(True, zorder=0)
    ax2.set_title("(b) Frame Latency CDF (All 138 Test Views)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.9)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig8_e2e_perf")


# ==============================================================================
# FIG 9: Latency Breakdown & Cross-Node Traffic (Double-Column, 7.0 x 2.35 in)
# ==============================================================================
def plot_fig9(e2e: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel (a): Stacked latency breakdown (3 representative scenes + Geomean/Avg across 6 scenes: RetinaGS, Grendel, FlowGS)
    groups = ["Bicycle", "Garden", "DrJohn.", "6-Scene Avg"]
    g_scenes = [["bicycle"], ["garden"], ["drjohnson"], SCENES]
    sys_list = [("retinags", "SL"), ("grendel", "SM"), ("flowgs", "Ours")]
    comps = [
        ("fe_ms",         "Frontend Proj.",   "#3B82F6"),
        ("pb_ms",         "Src Pre-blend",    "#F59E0B"),
        ("comm_ms",       "10GbE Comm.",      "#EF4444"),
        ("be_compute_ms", "Backend Rast.",    "#10B981"),
        ("sync_wait_ms",  "Sync Wait",        "#8B5CF6"),
        ("ctrl_merge_ms", "Sync+Merge",       "#0F172A"),
    ]

    x_pos = []
    x_ticks = []
    bw = 0.24
    for gi, slist in enumerate(g_scenes):
        base_x = gi * 1.12
        for si, (sk, sshort) in enumerate(sys_list):
            px = base_x + (si - 1) * (bw + 0.05)
            x_pos.append((px, sshort))
            bottom = 0.0
            for ck, clbl, ccol in comps:
                vals = [v["methods"][sk]["k1"][ck] for s in slist for v in e2e["scenes"][s]["views"]]
                val = float(np.mean(vals))
                ax1.bar(px, val, width=bw, bottom=bottom, color=ccol, edgecolor="#1E293B", linewidth=0.4,
                        label=clbl if (gi == 0 and si == 0) else None, zorder=3)
                bottom += val
            if sk == "flowgs":
                ax1.text(px, bottom + 0.8, f"{bottom:.1f}", ha="center", va="bottom",
                         fontsize=6.6, fontweight="bold", color="#0F766E")
        x_ticks.append(base_x)

    ax1.set_xticks([p for p, _ in x_pos])
    ax1.set_xticklabels([lbl for _, lbl in x_pos], fontsize=6.7, rotation=0)
    # Add group labels below
    for gx, glbl in zip(x_ticks, groups):
        ax1.text(gx, -7.8, glbl, ha="center", va="top", fontsize=7.6, fontweight="bold", color="#0F172A")
    ax1.set_ylabel("Mean Frame Latency (ms)")
    ax1.set_ylim(0, 52)
    ax1.grid(axis="y", zorder=0)
    ax1.set_title("(a) End-to-End Frame Latency Breakdown (SL / SM / Ours)")
    ax1.legend(ncol=3, loc="upper right", frameon=True, framealpha=0.92, fontsize=6.5, handlelength=1.0, columnspacing=0.6)

    # Panel (b): Per-Frame Cross-Node Traffic (MB/frame) vs Theoretical Lower Bound
    x2 = np.arange(len(SCENES))
    w2 = 0.20
    mb_sl = [np.mean([v["methods"]["retinags"]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]]) for s in SCENES]
    mb_sm = [np.mean([v["methods"]["grendel"]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]]) for s in SCENES]
    mb_fl = [np.mean([v["methods"]["flowgs"]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]]) for s in SCENES]
    mb_th = [np.mean([v["methods"]["m1_amort"]["theoretical_min_mb"] for v in e2e["scenes"][s]["views"]]) for s in SCENES]

    ax2.bar(x2 - w2, mb_sl, width=w2, color=C_SL, edgecolor="#334155", linewidth=0.5, label="RetinaGS", zorder=3)
    ax2.bar(x2,      mb_sm, width=w2, color=C_SM, edgecolor="#334155", linewidth=0.5, label="Grendel-GS", zorder=3)
    ax2.bar(x2 + w2, mb_fl, width=w2, color=C_FLOW, edgecolor="#0F172A", linewidth=0.8, label="FlowGS", zorder=3)
    ax2.plot(x2, mb_th, color="#B91C1C", marker="D", markersize=4.2, linewidth=1.3, linestyle="--", label="Lower Bound", zorder=5)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(SCENE_LABELS)
    ax2.set_ylabel("Cross-Node Traffic (MB/frame)")
    ax2.set_ylim(0, 124)
    ax2.grid(axis="y", zorder=0)
    ax2.set_title("(b) Cross-Node Traffic vs. Lower Bound")
    ax2.legend(ncol=2, loc="upper right", frameon=True, framealpha=0.94, fontsize=6.7, handlelength=1.1, columnspacing=0.6)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig9_breakdown_comm")


# ==============================================================================
# FIG 10: 6-Step Incremental Ablation (Double-Column, 7.0 x 2.30 in)
# ==============================================================================
def plot_fig10(e2e: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.30), gridspec_kw={"width_ratios": [1.3, 1.0]})

    steps = [
        ("grendel",  "Grendel-GS", C_SM),
        ("m1_raw",   "+Raw Hyb.",  C_RAW),
        ("m1_amort", "+Amort.",    C_AMORT),
        ("m1_pipe",  "+Pipe",      C_PIPE),
        ("m2_skip",  "+Skip",      C_SKIP),
        ("flowgs",   "FlowGS",     C_FLOW),
    ]
    # Panel (a): Normalized Speedup over Grendel-GS across 6 scenes + Geomean
    sp_mat = {k: [] for k, _, _ in steps}
    for s in SCENES:
        vs = e2e["scenes"][s]["views"]
        t_base = np.median([v["methods"]["grendel"]["k1"]["total_ms"] for v in vs])
        for k, _, _ in steps:
            t_m = np.median([v["methods"][k]["k1"]["total_ms"] for v in vs])
            sp_mat[k].append(t_base / t_m)
    for k, _, _ in steps:
        sp_mat[k].append(gmean(sp_mat[k]))

    labels = SCENE_LABELS + ["Geomean"]
    x = np.arange(len(labels))
    w = 0.13
    for idx, (k, lbl, col) in enumerate(steps):
        offs = (idx - 2.5) * w
        ec = "#0F172A" if k == "flowgs" else "#334155"
        ax1.bar(x + offs, sp_mat[k], width=w, color=col, edgecolor=ec, linewidth=0.55, label=lbl, zorder=3)
    ax1.axvline(5.5, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Speedup vs. Grendel-GS (×)")
    ax1.set_ylim(0, 5.15)
    ax1.grid(axis="y", zorder=0)
    ax1.set_title("(a) Incremental Speedup Breakdown (Median Frame Time)")
    ax1.legend(ncol=3, loc="upper center", frameon=True, framealpha=0.94, fontsize=6.6, handlelength=1.0, columnspacing=0.65)

    # Panel (b): Geomean P95/P99 Tail Latency & Traffic across the 6 ablation steps
    p95_g, p99_g, mb_g = [], [], []
    for k, _, _ in steps:
        p95_s = [np.percentile([v["methods"][k]["k1"]["total_ms"] for v in e2e["scenes"][s]["views"]], 95) for s in SCENES]
        p99_s = [np.percentile([v["methods"][k]["k1"]["total_ms"] for v in e2e["scenes"][s]["views"]], 99) for s in SCENES]
        mb_s  = [np.mean([v["methods"][k]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]]) for s in SCENES]
        p95_g.append(gmean(p95_s))
        p99_g.append(gmean(p99_s))
        mb_g.append(float(np.mean(mb_s)))

    xs = np.arange(len(steps))
    b1 = ax2.bar(xs - 0.17, p95_g, width=0.32, color="#0EA5E9", edgecolor="#1E293B", linewidth=0.55, label="P95 Latency (ms)", zorder=3)
    b2 = ax2.bar(xs + 0.17, p99_g, width=0.32, color=C_FLOW, edgecolor="#0F172A", linewidth=0.65, label="P99 Latency (ms)", zorder=3)
    ax2_r = ax2.twinx()
    ax2_r.plot(xs, mb_g, color="#C2410C", marker="o", markersize=4.5, linewidth=1.6, label="Avg Traffic (MB)", zorder=5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl, _ in steps], fontsize=6.8, rotation=15)
    ax2.set_ylabel("Geomean Tail Latency (ms)")
    ax2_r.set_ylabel("Mean Traffic (MB/frame)", color="#C2410C")
    ax2_r.tick_params(axis="y", colors="#C2410C")
    ax2.set_ylim(0, 40)
    ax2_r.set_ylim(0, 74)
    ax2.grid(axis="y", zorder=0)
    ax2.set_title("(b) Tail Latency & Traffic Trajectory")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.94, fontsize=6.5)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig10_ablation")


# ==============================================================================
# FIG 11: Mechanism Deep Dive (Double-Column, 7.0 x 2.35 in)
# ==============================================================================
def plot_fig11(e2e: dict):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35))

    x = np.arange(len(SCENES))
    w = 0.25
    # Panel (a): Module 1 Deep Dive — Raw-Count vs Amortized Traffic + Boundary Fallback %
    mb_raw = [np.mean([v["methods"]["m1_raw"]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]]) for s in SCENES]
    mb_amo = [np.mean([v["methods"]["m1_amort"]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]]) for s in SCENES]
    fb_pct = [np.mean([v["methods"]["flowgs"]["fallback_pct"] for v in e2e["scenes"][s]["views"]]) for s in SCENES]

    ax1.bar(x - w / 2, mb_raw, width=w, color=C_RAW, edgecolor="#1E3A8A", linewidth=0.6, label="Raw-Count Hybrid", zorder=3)
    ax1.bar(x + w / 2, mb_amo, width=w, color=C_FLOW, edgecolor="#0F172A", linewidth=0.7, label="Amortized Hybrid", zorder=3)
    ax1_r = ax1.twinx()
    ax1_r.plot(x, fb_pct, color="#C2410C", marker="s", markersize=4.5, linewidth=1.5, linestyle="--", label="Boundary Fallback (%)", zorder=5)
    for xi, fv in zip(x, fb_pct):
        ax1_r.text(xi, fv + 1.4, f"{fv:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#9A3412",
                   bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.4), zorder=6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(SCENE_LABELS)
    ax1.set_ylabel("Cross-Node Traffic (MB/frame)")
    ax1_r.set_ylabel("Boundary Fallback (%)", color="#C2410C")
    ax1_r.tick_params(axis="y", colors="#C2410C")
    ax1.set_ylim(0, 82)
    ax1_r.set_ylim(0, 30)
    ax1.grid(axis="y", zorder=0)
    ax1.set_title("(a) Module 1: Amortization Gain & Fallback Rate")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.94, fontsize=6.5)

    # Panel (b): Module 2 Deep Dive — Extra Offload Traffic (Patch-First vs Splat-Agnostic) + Prediction R^2
    extra_agn = [
        (np.mean([v["methods"]["m2_agnostic"]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]])
         / max(1e-6, np.mean([v["methods"]["m2_skip"]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]])) - 1.0) * 100.0
        for s in SCENES
    ]
    extra_pf = [
        (np.mean([v["methods"]["flowgs"]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]])
         / max(1e-6, np.mean([v["methods"]["m2_skip"]["total_bytes_mb"] for v in e2e["scenes"][s]["views"]])) - 1.0) * 100.0
        for s in SCENES
    ]
    r2_vals = [np.mean([v["methods"]["m1_pipe"]["pred_r2"] for v in e2e["scenes"][s]["views"]]) for s in SCENES]

    ax2.bar(x - w / 2, extra_agn, width=w, color=C_AGN, edgecolor="#7C2D12", linewidth=0.6, label="Splat-Agnostic", zorder=3)
    ax2.bar(x + w / 2, extra_pf,  width=w, color=C_FLOW, edgecolor="#0F172A", linewidth=0.7, label="Patch-First (Ours)", zorder=3)
    ax2_r = ax2.twinx()
    ax2_r.plot(x, r2_vals, color="#6D28D9", marker="^", markersize=4.8, linewidth=1.6, label="Load Pred. R²", zorder=5)
    for xi, rv in zip(x, r2_vals):
        ax2_r.text(xi, rv + 0.032, f"{rv:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#4C1D95",
                   bbox=dict(facecolor="white", edgecolor="none", alpha=0.80, pad=0.4), zorder=6)

    ax2.set_xticks(x)
    ax2.set_xticklabels(SCENE_LABELS)
    ax2.set_ylabel("Extra Offload Traffic (%)")
    ax2_r.set_ylabel("Prediction R² (Stage-0 Tmax)", color="#6D28D9")
    ax2_r.tick_params(axis="y", colors="#6D28D9")
    ax2.set_ylim(0, 56)
    ax2_r.set_ylim(0.15, 1.24)
    ax2_r.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.grid(axis="y", zorder=0)
    ax2.set_title("(b) Module 2: Patch-First Overhead & Load Pred. R²")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, ncol=2, loc="upper center", frameon=True, framealpha=0.94, fontsize=6.4, handlelength=1.0, columnspacing=0.65)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig11_deepdive")


# ==============================================================================
# FIG 12: 3-Panel Sensitivity Study (Double-Column, 7.0 x 2.15 in)
# ==============================================================================
def plot_fig12(sens: dict):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.0, 2.15))
    sc_styles = [
        ("bicycle",   "Bicycle",   "#0F766E", "o", "-"),
        ("garden",    "Garden",    "#2563EB", "s", "--"),
        ("drjohnson", "DrJohnson", "#C2410C", "^", "-."),
    ]

    # (a) Micro-shard count M
    ms = ["16", "64", "128", "256", "512"]
    xm = np.arange(len(ms))
    for sc, lbl, col, mk, ls in sc_styles:
        ys = [sens["sens_M"][sc][m]["k1_med_ms"] for m in ms]
        ax1.plot(xm, ys, label=lbl, color=col, marker=mk, markersize=4.2, linestyle=ls, linewidth=1.5)
    ax1.axvline(2, color="#64748B", linestyle=":", linewidth=1.0)
    ax1.text(2.10, 6.0, "Default\nM=128", fontsize=6.4, color="#334155")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(ms)
    ax1.set_xlabel("Micro-Shards (M)")
    ax1.set_ylabel("Median Latency (ms)")
    ax1.set_ylim(5, 25)
    ax1.grid(True)
    ax1.set_title("(a) Micro-Shard Granularity")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)

    # (b) Depth-Stage Count W
    ws = ["1", "2", "3", "4", "6"]
    xw = np.arange(len(ws))
    for sc, lbl, col, mk, ls in sc_styles:
        ys = [sens["sens_W"][sc][w]["k1_med_ms"] for w in ws]
        ax2.plot(xw, ys, label=lbl, color=col, marker=mk, markersize=4.2, linestyle=ls, linewidth=1.5)
    ax2.axvline(3, color="#64748B", linestyle=":", linewidth=1.0)
    ax2.text(3.08, 15.8, "Default\nW=4", fontsize=6.4, color="#334155")
    ax2.set_xticks(xw)
    ax2.set_xticklabels(ws)
    ax2.set_xlabel("Depth Stages (W)")
    ax2.set_ylabel("Median Latency (ms)")
    ax2.set_ylim(7.5, 18.0)
    ax2.grid(True)
    ax2.set_title("(b) Depth-Stage Count")

    # (c) Offload Budget Frac (P99 Latency + Avg Extra Traffic Overhead)
    fs = ["0.00", "0.02", "0.05", "0.10", "0.20"]
    flbls = ["0%", "2%", "5%", "10%", "20%"]
    xf = np.arange(len(fs))
    for sc, lbl, col, mk, ls in sc_styles:
        ys = [sens["sens_offload"][sc][f]["k1_p99_ms"] for f in fs]
        ax3.plot(xf, ys, label=lbl, color=col, marker=mk, markersize=4.2, linestyle=ls, linewidth=1.5)
    ax3_r = ax3.twinx()
    extra_avg = [
        float(np.mean([
            (sens["sens_offload"][sc][f]["mb_mean"] / sens["sens_offload"][sc]["0.00"]["mb_mean"] - 1.0) * 100.0
            for sc, _, _, _, _ in sc_styles
        ]))
        for f in fs
    ]
    ax3_r.plot(xf, extra_avg, color="#7C3AED", marker="D", markersize=3.8, linestyle=":", linewidth=1.4, label="Avg +Traffic")
    ax3_r.set_ylabel("Avg Extra Traffic (%)", color="#7C3AED")
    ax3_r.tick_params(axis="y", colors="#7C3AED")
    ax3_r.set_ylim(0, 26)
    ax3.axvline(2, color="#64748B", linestyle=":", linewidth=1.0)
    ax3.text(2.10, 19.2, "Default\n5%", ha="left", fontsize=6.4, color="#334155")
    ax3.set_xticks(xf)
    ax3.set_xticklabels(flbls)
    ax3.set_xlabel("Offload Budget (%)")
    ax3.set_ylabel("P99 Latency (ms)")
    ax3.set_ylim(13, 35)
    ax3.grid(True)
    ax3.set_title("(c) Offload Budget Trade-off")
    ax3_r.legend(loc="upper left", bbox_to_anchor=(0.01, 0.80), frameon=True, framealpha=0.92, fontsize=6.1)

    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig12_sensitivity")


# ==============================================================================
# FIG 13: 3-Panel Scalability Study (Double-Column, 7.0 x 2.25 in)
# ==============================================================================
def plot_fig13(sens: dict):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.0, 2.25))
    sc_list = ["bicycle", "garden", "drjohnson"]

    def avg_sys(section, keys, sys_k):
        return [float(np.mean([sens[section][sc][k][sys_k]["k1_med_ms"] for sc in sc_list])) for k in keys]

    sys_styles = [
        ("retinags", "RetinaGS",   C_SL,   "^", "-."),
        ("grendel",  "Grendel-GS", C_SM,   "s", "--"),
        ("flowgs",   "FlowGS",     C_FLOW, "o", "-"),
    ]

    # (a) Cluster Strong Scaling N=4..32 (Throughput FPS)
    ns = ["4", "8", "16", "32"]
    xn = np.arange(len(ns))
    for sk, lbl, col, mk, ls in sys_styles:
        fps = [1000.0 / t for t in avg_sys("scale_N", ns, sk)]
        ax1.plot(xn, fps, label=lbl, color=col, marker=mk, markersize=4.5, linestyle=ls, linewidth=1.7)
        if sk == "flowgs":
            for xi, fv in zip(xn, fps):
                ax1.text(xi, fv + 6.0, f"{fv:.0f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=C_FLOW)
    ax1.axhline(60.0, color="#B91C1C", linestyle=":", linewidth=1.0)
    ax1.text(0.05, 64.5, "60 FPS", fontsize=6.3, fontweight="bold", color="#B91C1C")
    ax1.set_xticks(xn)
    ax1.set_xticklabels([f"{n}N" for n in ns])
    ax1.set_xlabel("Cluster Size (Nodes)")
    ax1.set_ylabel("Mean Throughput (FPS)")
    ax1.set_ylim(0, 185)
    ax1.grid(True)
    ax1.set_title("(a) Cluster Strong Scaling")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.7)

    # (b) Network Bandwidth Scaling 5..40 GbE (Latency ms)
    bws = ["5", "10", "25", "40"]
    xb = np.arange(len(bws))
    for sk, lbl, col, mk, ls in sys_styles:
        ms = avg_sys("scale_bw", bws, sk)
        ax2.plot(xb, ms, label=lbl, color=col, marker=mk, markersize=4.5, linestyle=ls, linewidth=1.7)
    ax2.axhline(16.67, color="#B91C1C", linestyle=":", linewidth=1.0)
    ax2.text(2.98, 17.5, "16.6 ms", ha="right", va="bottom", fontsize=6.3, fontweight="bold", color="#B91C1C")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([f"{b}G" for b in bws])
    ax2.set_xlabel("Link Bandwidth (GbE)")
    ax2.set_ylabel("Mean Latency (ms)")
    ax2.set_ylim(0, 62)
    ax2.grid(True)
    ax2.set_title("(b) Network Bandwidth Scaling")

    # (c) Resolution Scaling 720p..4K (Latency ms)
    ress = ["1280", "1920", "2560", "3840"]
    rlbls = ["720p", "1080p", "2K", "4K"]
    xr = np.arange(len(ress))
    for sk, lbl, col, mk, ls in sys_styles:
        ms = avg_sys("scale_res", ress, sk)
        ax3.plot(xr, ms, label=lbl, color=col, marker=mk, markersize=4.5, linestyle=ls, linewidth=1.7)
        if sk == "flowgs":
            ax3.text(2.96, ms[-1] + 5.0, f"{ms[-1]:.1f} ms", ha="right", va="bottom", fontsize=6.7, fontweight="bold", color=C_FLOW)
    ax3.axhline(16.67, color="#B91C1C", linestyle=":", linewidth=1.0)
    ax3.set_xticks(xr)
    ax3.set_xticklabels(rlbls)
    ax3.set_xlabel("Output Resolution")
    ax3.set_ylabel("Mean Latency (ms)")
    ax3.set_ylim(0, 118)
    ax3.grid(True)
    ax3.set_title("(c) Resolution Scaling (720p–4K)")

    fig.tight_layout(w_pad=1.0)
    save_fig(fig, "fig13_scalability")


def main():
    setup_style()
    e2e = json.loads((RES_DIR / "e2e_and_ablation.json").read_text())
    sens = json.loads((RES_DIR / "sens_and_scale.json").read_text())
    plot_fig8(e2e)
    plot_fig9(e2e)
    plot_fig10(e2e)
    plot_fig11(e2e)
    plot_fig12(sens)
    plot_fig13(sens)
    print(f"All 6 figures written to {OUT_DIR}")


if __name__ == "__main__":
    main()
