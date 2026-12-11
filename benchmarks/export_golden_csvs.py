#!/usr/bin/env python3
"""Export Golden-Ratio CSVs (Fig. 8, Fig. 9, Fig. 10) and print verified Evaluation numbers from e2e_and_ablation.json."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results/e2e_and_ablation.json"
CSV_DIR = ROOT / "results/csv"
CSV_DIR.mkdir(parents=True, exist_ok=True)

SCENES = [
    ("bicycle", "Bicycle"),
    ("garden", "Garden"),
    ("stump", "Stump"),
    ("treehill", "Treehill"),
    ("flowers", "Flowers"),
    ("drjohnson", "DrJohn."),
]


def geomean(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr))))


def main():
    data = json.loads(JSON_PATH.read_text())

    # ── 1) Fig. 8(a): Median Throughput (FPS) across 6 scenes + GMean ────────
    # Note: 'grendel_hist' implements published Grendel-GS (Uniform 3D + Historical-Runtime 2D).
    methods_8a = [
        ("single", "Single-Orin"),
        ("retinags", "RetinaGS"),
        ("lpt", "LPT"),
        ("grendel_hist", "Grendel-GS"),
        ("flowgs", "FlowGS"),
    ]
    fps_by_m = {k: [] for k, _ in methods_8a}
    rows_8a = [
        ["group", "label", "Throughput (FPS)"],
        ["__caption__", "", "(a) End-to-End Throughput Across 6 Scenes"],
        ["__hline__", "60", "60 FPS SLO (16.6 ms)", "left"],
    ]
    for s_key, s_disp in SCENES:
        vs = data["scenes"][s_key]["views"]
        for m_key, m_disp in methods_8a:
            if m_key == "single":
                med_ms = float(np.median([v["single_orin_ms"] for v in vs]))
            else:
                med_ms = float(np.median([v["methods"][m_key]["k1"]["total_ms"] for v in vs]))
            fps = 1000.0 / med_ms
            fps_by_m[m_key].append(fps)
            rows_8a.append([s_disp, m_disp, f"{fps:.2f}"])

    gm_fps = {}
    for m_key, m_disp in methods_8a:
        gm = geomean(fps_by_m[m_key])
        gm_fps[m_key] = gm
        rows_8a.append(["GMean", m_disp, f"{gm:.2f}"])

    with open(CSV_DIR / "fig8a_throughput.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_8a)

    # ── 2) Fig. 8(b): Pooled 138-view Latency CDF ────────────────────────────
    rows_8b = [
        ["series", "Frame Latency (ms)"],
        ["__caption__", "(b) Frame Latency CDF (All 138 Test Views)"],
        ["__ylabel__", "Cumulative Views (%)"],
        ["__xlim__", "0", "55"],
        ["__vline__", "16.67", "16.6 ms (60 FPS)", "right"],
    ]
    cdf_methods = [
        ("flowgs", "FlowGS"),
        ("grendel_hist", "Grendel-GS"),
        ("lpt", "LPT"),
        ("retinags", "RetinaGS"),
    ]
    pooled = {k: [] for k, _ in cdf_methods}
    for m_key, m_disp in cdf_methods:
        for s_key, _ in SCENES:
            for v in data["scenes"][s_key]["views"]:
                val = float(v["methods"][m_key]["k1"]["total_ms"])
                pooled[m_key].append(val)
                rows_8b.append([m_disp, f"{val:.4f}"])

    with open(CSV_DIR / "fig8b_latency_cdf.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_8b)

    # ── 3) Fig. 9(a): Per-scene Mean Latency Breakdown (R / G / F) ───────────
    rows_9a = [
        ["group", "major_group", "minor_group", "bar", "segment", "Mean Latency (ms)"],
        ["__caption__", "", "", "", "", "(a) End-to-End Frame Latency Breakdown"],
        ["__legend__", "", "", "", "", "R: RetinaGS   G: Grendel-GS   F: FlowGS"],
        ["__palette__", "", "", "", "", "#3B82F6 #F59E0B #EF4444 #10B981 #64748B"],
    ]
    bd_summary = {m: {c: [] for c in ["fe", "pb", "comm", "be", "sw", "ctrl", "tot"]} for m in ["retinags", "grendel_hist", "flowgs"]}
    for s_key, s_disp in SCENES:
        vs = data["scenes"][s_key]["views"]
        for m_key, tag in [("retinags", "R"), ("grendel_hist", "G"), ("flowgs", "F")]:
            fe = float(np.mean([v["methods"][m_key]["k1"]["fe_ms"] for v in vs]))
            pb = float(np.mean([v["methods"][m_key]["k1"]["pb_ms"] for v in vs]))
            cm = float(np.mean([v["methods"][m_key]["k1"]["comm_ms"] for v in vs]))
            be = float(np.mean([v["methods"][m_key]["k1"]["be_compute_ms"] for v in vs]))
            sw = float(np.mean([v["methods"][m_key]["k1"]["sync_wait_ms"] for v in vs]))
            ct = float(np.mean([v["methods"][m_key]["k1"]["ctrl_merge_ms"] for v in vs]))
            tot = float(np.mean([v["methods"][m_key]["k1"]["total_ms"] for v in vs]))
            bd_summary[m_key]["fe"].append(fe)
            bd_summary[m_key]["pb"].append(pb)
            bd_summary[m_key]["comm"].append(cm)
            bd_summary[m_key]["be"].append(be)
            bd_summary[m_key]["sw"].append(sw)
            bd_summary[m_key]["ctrl"].append(ct)
            bd_summary[m_key]["tot"].append(tot)
            for seg_name, seg_val in [
                ("Frontend", fe),
                ("Pre-blend", pb),
                ("Comm.", cm),
                ("Backend", be),
                ("Sync/Wait", sw + ct),
            ]:
                rows_9a.append([f"{s_disp}-{tag}", s_disp, tag, "Latency", seg_name, f"{seg_val:.3f}"])

    with open(CSV_DIR / "fig9a_breakdown.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_9a)

    # ── 4) Fig. 9(b): Cross-Node Traffic vs Lower Bound ──────────────────────
    rows_9b = [
        ["group", "label", "Traffic (MB/frame)"],
        ["__caption__", "", "(b) Cross-Node Traffic vs. Lower Bound"],
    ]
    rows_9b_lb = [["group", "label", "Traffic (Lower Bound)"]]
    tr_summary = {m: [] for m in ["retinags", "grendel_hist", "flowgs", "lb"]}
    for s_key, s_disp in SCENES:
        vs = data["scenes"][s_key]["views"]
        for m_key, m_disp in [("retinags", "RetinaGS"), ("grendel_hist", "Grendel-GS"), ("flowgs", "FlowGS")]:
            mb = float(np.mean([v["methods"][m_key]["total_bytes_mb"] for v in vs]))
            tr_summary[m_key].append(mb)
            rows_9b.append([s_disp, m_disp, f"{mb:.2f}"])
        lb = float(np.mean([v["methods"]["flowgs"]["theoretical_min_mb"] for v in vs]))
        tr_summary["lb"].append(lb)
        rows_9b_lb.append([s_disp, "Lower Bound", f"{lb:.2f}"])

    with open(CSV_DIR / "fig9b_traffic.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_9b)
    with open(CSV_DIR / "fig9b_lower_bound.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_9b_lb)

    # ── 5) Fig. 10: Progressive Ablation (P95 Speedup + Norm. Traffic) ───────
    ab_methods = [
        ("grendel_hist", "Base"),
        ("b0_interleave", "+Interl."),
        ("m1_amort", "+Hybrid"),
        ("m1_pipe", "+Pipe"),
        ("flowgs", "FlowGS"),
    ]
    rows_10_sp = [["group", "label", "P95 Speedup"]]
    rows_10_tr = [["group", "label", "Norm. Traffic"]]
    ab_sp = {k: [] for k, _ in ab_methods}
    ab_tr = {k: [] for k, _ in ab_methods}
    ab_p99_sp = {k: [] for k, _ in ab_methods}
    ab_med_sp = {k: [] for k, _ in ab_methods}

    for s_key, s_disp in SCENES:
        vs = data["scenes"][s_key]["views"]
        base_p95 = float(np.percentile([v["methods"]["grendel_hist"]["k1"]["total_ms"] for v in vs], 95))
        base_p99 = float(np.percentile([v["methods"]["grendel_hist"]["k1"]["total_ms"] for v in vs], 99))
        base_med = float(np.median([v["methods"]["grendel_hist"]["k1"]["total_ms"] for v in vs]))
        base_mb = float(np.mean([v["methods"]["grendel_hist"]["total_bytes_mb"] for v in vs]))
        for m_key, m_disp in ab_methods:
            arr = [v["methods"][m_key]["k1"]["total_ms"] for v in vs]
            p95 = float(np.percentile(arr, 95))
            p99 = float(np.percentile(arr, 99))
            med = float(np.median(arr))
            mb = float(np.mean([v["methods"][m_key]["total_bytes_mb"] for v in vs]))
            sp = base_p95 / p95
            nt = mb / base_mb
            ab_sp[m_key].append(sp)
            ab_tr[m_key].append(nt)
            ab_p99_sp[m_key].append(base_p99 / p99)
            ab_med_sp[m_key].append(base_med / med)
            rows_10_sp.append([s_disp, m_disp, f"{sp:.3f}"])
            rows_10_tr.append([s_disp, m_disp, f"{nt:.3f}"])

    with open(CSV_DIR / "fig10_ablation_speedup.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_10_sp)
    with open(CSV_DIR / "fig10_ablation_traffic.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_10_tr)

    # ── 6) Fig. 11(a) & (b): Module 1 Deep Dive (Mean & Worst-Case Fallback) ─
    rows_11a_bar = [
        ["group", "label", "Traffic (MB/frame)"],
        ["__caption__", "", "(a) Amortized vs. Raw-Count Traffic & Mean Fallback"],
    ]
    rows_11a_line = [["group", "label", "Fallback (%)"]]
    rows_11b_bar = [
        ["group", "label", "Worst Traffic (MB)"],
        ["__caption__", "", "(b) Worst-Case Boundary-Fallback View Across Scenes"],
    ]
    rows_11b_line = [["group", "label", "Peak Fallback (%)"]]

    print("\n=== 6.3 MODULE 1 DEEP DIVE (FIG 11) ===")
    for s_key, s_disp in SCENES:
        vs = data["scenes"][s_key]["views"]
        gre_mean = float(np.mean([v["methods"]["grendel"]["total_bytes_mb"] for v in vs]))
        raw_mean = float(np.mean([v["methods"]["m1_raw"]["total_bytes_mb"] for v in vs]))
        amo_mean = float(np.mean([v["methods"]["m1_amort"]["total_bytes_mb"] for v in vs]))
        fb_mean = float(np.mean([v["methods"]["m1_amort"]["fallback_pct"] for v in vs]))
        rows_11a_bar.append([s_disp, "Grendel-GS", f"{gre_mean:.2f}"])
        rows_11a_bar.append([s_disp, "Raw-Count", f"{raw_mean:.2f}"])
        rows_11a_bar.append([s_disp, "Amortized", f"{amo_mean:.2f}"])
        rows_11a_line.append([s_disp, "Fallback", f"{fb_mean:.2f}"])

        wv = max(vs, key=lambda v: v["methods"]["m1_amort"]["fallback_pct"])
        w_gre = float(wv["methods"]["grendel"]["total_bytes_mb"])
        w_raw = float(wv["methods"]["m1_raw"]["total_bytes_mb"])
        w_amo = float(wv["methods"]["m1_amort"]["total_bytes_mb"])
        w_fb = float(wv["methods"]["m1_amort"]["fallback_pct"])
        rows_11b_bar.append([s_disp, "Grendel-GS", f"{w_gre:.2f}"])
        rows_11b_bar.append([s_disp, "Raw-Count", f"{w_raw:.2f}"])
        rows_11b_bar.append([s_disp, "Amortized", f"{w_amo:.2f}"])
        rows_11b_line.append([s_disp, "Peak Fallback", f"{w_fb:.2f}"])
        print(f"  {s_disp:8s} | Mean: Raw={raw_mean:5.2f} Amo={amo_mean:5.2f} (-{(1-amo_mean/raw_mean)*100:4.1f}%) fb={fb_mean:4.1f}% | Worst({wv['img_name']}): Gre={w_gre:5.1f} Raw={w_raw:5.1f} Amo={w_amo:5.1f} (-{(1-w_amo/w_raw)*100:4.1f}%) peak_fb={w_fb:4.1f}%")

    with open(CSV_DIR / "fig11a_m1_traffic.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_11a_bar)
    with open(CSV_DIR / "fig11a_m1_fallback.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_11a_line)
    with open(CSV_DIR / "fig11b_m1_worst_traffic.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_11b_bar)
    with open(CSV_DIR / "fig11b_m1_worst_fallback.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_11b_line)

    # ── 7) Fig. 12(a) & (b): Module 2 Deep Dive (Extra Traffic & R² + Tail CDF) ─
    rows_12a_bar = [
        ["group", "label", "Extra Traffic (%)"],
        ["__caption__", "", "(a) Offload Traffic Overhead & Stage-0 Pred. R²"],
    ]
    rows_12a_line = [["group", "label", "Pred. R²"]]
    for s_key, s_disp in SCENES:
        vs = data["scenes"][s_key]["views"]
        sk_mb = float(np.mean([v["methods"]["m2_skip"]["total_bytes_mb"] for v in vs]))
        ag_mb = float(np.mean([v["methods"]["m2_agnostic"]["total_bytes_mb"] for v in vs]))
        fg_mb = float(np.mean([v["methods"]["flowgs"]["total_bytes_mb"] for v in vs]))
        ag_ov = (ag_mb / sk_mb - 1.0) * 100.0
        fg_ov = (fg_mb / sk_mb - 1.0) * 100.0
        r2 = float(np.mean([v["methods"]["flowgs"]["pred_r2"] for v in vs]))
        rows_12a_bar.append([s_disp, "Splat-Agnostic", f"{ag_ov:.2f}"])
        rows_12a_bar.append([s_disp, "Patch-First", f"{fg_ov:.2f}"])
        rows_12a_line.append([s_disp, "Pred. R²", f"{r2:.3f}"])

    with open(CSV_DIR / "fig12a_m2_overhead.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_12a_bar)
    with open(CSV_DIR / "fig12a_m2_r2.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_12a_line)

    p95_pooled_fg = float(np.percentile(pooled["flowgs"], 95))
    rows_12b_cdf = [
        ["series", "Frame Latency (ms)"],
        ["__caption__", "(b) Upper-Tail Latency CDF Across All 138 Views"],
        ["__ylabel__", "Cumulative Views (%)"],
        ["__xlim__", "5", "13"],
        ["__ylim__", "50", "102"],
        ["__vline__", f"{p95_pooled_fg:.2f}", f"FlowGS P95 ({p95_pooled_fg:.1f} ms)", "right_mid"],
    ]
    for m_key, m_disp in [
        ("flowgs", "Patch-First"),
        ("m2_agnostic", "Splat-Agnostic"),
        ("m2_skip", "No-Offload"),
    ]:
        for s_key, _ in SCENES:
            for v in data["scenes"][s_key]["views"]:
                rows_12b_cdf.append([m_disp, f"{float(v['methods'][m_key]['k1']['total_ms']):.4f}"])

    with open(CSV_DIR / "fig12b_m2_tail_cdf.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_12b_cdf)

    # ── Print Verified Numbers Summary for paper/Evaluation.md ───────────────
    print("=== 6.2 QUALITY & FP32-vs-FP16 DECOMPOSITION (TABLE II) ===")
    has_lpips = "ref_gt_lpips" in data["scenes"]["bicycle"]["views"][0]["quality"]
    q_keys = ["ref_gt_psnr", "ref_gt_ssim", "retinags_gt_psnr", "retinags_gt_ssim", "flowgs_gt_psnr", "flowgs_gt_ssim"]
    if has_lpips:
        q_keys += ["ref_gt_lpips", "retinags_gt_lpips", "flowgs_gt_lpips"]
    q_all = {k: [] for k in q_keys}
    f32_ref, f16_ref, r32_ref, r16_ref = [], [], [], []
    f32_gt, r32_gt = [], []
    for s_key, s_disp in SCENES:
        vs = data["scenes"][s_key]["views"]
        vals = {k: float(np.mean([v["quality"][k] for v in vs])) for k in q_keys}
        for k, val in vals.items():
            q_all[k].append(val)
        lp_r = f"/{vals['ref_gt_lpips']:.3f}" if has_lpips else ""
        lp_ret = f"/{vals['retinags_gt_lpips']:.3f}" if has_lpips else ""
        lp_f = f"/{vals['flowgs_gt_lpips']:.3f}" if has_lpips else ""
        print(f"  {s_disp:8s} | Ref {vals['ref_gt_psnr']:.2f}/{vals['ref_gt_ssim']:.3f}{lp_r} | Ret {vals['retinags_gt_psnr']:.2f}/{vals['retinags_gt_ssim']:.3f}{lp_ret} | Flw {vals['flowgs_gt_psnr']:.2f}/{vals['flowgs_gt_ssim']:.3f}{lp_f}")
        if "flowgs_fp32_vs_ref_psnr" in vs[0]["quality"]:
            f32_r = float(np.mean([v["quality"]["flowgs_fp32_vs_ref_psnr"] for v in vs]))
            f16_r = float(np.mean([v["quality"]["flowgs_vs_ref_psnr"] for v in vs]))
            r32_r = float(np.mean([v["quality"]["retinags_fp32_vs_ref_psnr"] for v in vs]))
            r16_r = float(np.mean([v["quality"]["retinags_vs_ref_psnr"] for v in vs]))
            f32_g = float(np.mean([v["quality"]["flowgs_fp32_gt_psnr"] for v in vs]))
            r32_g = float(np.mean([v["quality"]["retinags_fp32_gt_psnr"] for v in vs]))
            f32_ref.append(f32_r); f16_ref.append(f16_r); r32_ref.append(r32_r); r16_ref.append(r16_r)
            f32_gt.append(f32_g); r32_gt.append(r32_g)
            print(f"    FP32-Audit: FlowGS_FP32_gt={f32_g:.2f} (vsRef={f32_r:.2f}) vs FP16_gt={vals['flowgs_gt_psnr']:.2f} (vsRef={f16_r:.2f}) | Ret_FP32_gt={r32_g:.2f} (vsRef={r32_r:.2f}) vs FP16_gt={vals['retinags_gt_psnr']:.2f}")
    lp_ar = f"/{np.mean(q_all['ref_gt_lpips']):.3f}" if has_lpips else ""
    lp_aret = f"/{np.mean(q_all['retinags_gt_lpips']):.3f}" if has_lpips else ""
    lp_af = f"/{np.mean(q_all['flowgs_gt_lpips']):.3f}" if has_lpips else ""
    print(f"  Average  | Ref {np.mean(q_all['ref_gt_psnr']):.2f}/{np.mean(q_all['ref_gt_ssim']):.3f}{lp_ar} | Ret {np.mean(q_all['retinags_gt_psnr']):.2f}/{np.mean(q_all['retinags_gt_ssim']):.3f}{lp_aret} | Flw {np.mean(q_all['flowgs_gt_psnr']):.2f}/{np.mean(q_all['flowgs_gt_ssim']):.3f}{lp_af}")
    if f32_ref:
        print(f"  6-Scene Audit Avg: FlowGS_FP32_gt={np.mean(f32_gt):.3f} (vsRef={np.mean(f32_ref):.2f} dB) | FlowGS_FP16_gt={np.mean(q_all['flowgs_gt_psnr']):.3f} (vsRef={np.mean(f16_ref):.2f} dB) | Ret_FP32_gt={np.mean(r32_gt):.3f} (vsRef={np.mean(r32_ref):.2f} dB)")

    print("\n=== EQ.(3) SHARED-SPLAT OVER-SELECTION AUDIT (138 VIEWS) ===")
    os_grp, os_mb, os_pct = [], [], []
    for s_key, s_disp in SCENES:
        vs = data["scenes"][s_key]["views"]
        if "overselect_group_pct" in vs[0]["methods"]["flowgs"]:
            g = float(np.mean([v["methods"]["flowgs"]["overselect_group_pct"] for v in vs]))
            m = float(np.mean([v["methods"]["flowgs"]["overselect_excess_mb"] for v in vs]))
            p = float(np.mean([v["methods"]["flowgs"]["overselect_excess_pct"] for v in vs]))
            os_grp.append(g); os_mb.append(m); os_pct.append(p)
            print(f"  {s_disp:8s}: overselect_groups={g:.2f}% | excess={m:.2f} MB ({p:.2f}% of frame traffic)")
    if os_grp:
        print(f"  6-Scene Mean: overselect_groups={np.mean(os_grp):.2f}% | excess={np.mean(os_mb):.2f} MB ({np.mean(os_pct):.2f}% of frame traffic)")

    print("\n=== GRENDEL-GS HISTORICAL-RUNTIME 2D CHECK ===")
    if "grendel_hist" in data["scenes"]["bicycle"]["views"][0]["methods"]:
        gh_fps, gh_p95, gh_all = [], [], []
        for s_key, s_disp in SCENES:
            vs = data["scenes"][s_key]["views"]
            arr = [v["methods"]["grendel_hist"]["k1"]["total_ms"] for v in vs]
            gh_fps.append(1000.0 / float(np.median(arr)))
            gh_p95.append(float(np.percentile(arr, 95)))
            gh_all.extend(arr)
            print(f"  {s_disp:8s}: Hist-2D med={np.median(arr):.2f} ms ({1000/np.median(arr):.1f} FPS), P95={np.percentile(arr,95):.2f} ms")
        print(f"  Grendel-Hist GMean FPS={geomean(gh_fps):.2f} (FlowGS speedup={gm_fps['flowgs']/geomean(gh_fps):.2f}x) | GMean P95={geomean(gh_p95):.2f} ms | SLO={np.mean(np.array(gh_all)<=16.667)*100:.1f}%")

    print("\n=== 6.2 PERFORMANCE (FIG 8) ===")
    print(f"  GMean FPS: Single={gm_fps['single']:.2f}, Retina={gm_fps['retinags']:.2f}, LPT={gm_fps['lpt']:.2f}, Grendel-Hist={gm_fps['grendel_hist']:.2f}, FlowGS={gm_fps['flowgs']:.2f}")
    print(f"  Speedup FlowGS vs: Single={gm_fps['flowgs']/gm_fps['single']:.2f}x, Grendel-Hist={gm_fps['flowgs']/gm_fps['grendel_hist']:.2f}x, Retina={gm_fps['flowgs']/gm_fps['retinags']:.2f}x, LPT={gm_fps['flowgs']/gm_fps['lpt']:.2f}x")
    sp_vs_g = [fps_by_m["flowgs"][i] / fps_by_m["grendel_hist"][i] for i in range(6)]
    print(f"  Per-scene FlowGS/Grendel-Hist med speedup: {[round(x,2) for x in sp_vs_g]} (range {min(sp_vs_g):.2f}x - {max(sp_vs_g):.2f}x)")
    p95_scenes = [float(np.percentile([v["methods"]["flowgs"]["k1"]["total_ms"] for v in data["scenes"][s]["views"]], 95)) for s, _ in SCENES]
    p99_scenes = [float(np.percentile([v["methods"]["flowgs"]["k1"]["total_ms"] for v in data["scenes"][s]["views"]], 99)) for s, _ in SCENES]
    gp95_scenes = [float(np.percentile([v["methods"]["grendel_hist"]["k1"]["total_ms"] for v in data["scenes"][s]["views"]], 95)) for s, _ in SCENES]
    gp99_scenes = [float(np.percentile([v["methods"]["grendel_hist"]["k1"]["total_ms"] for v in data["scenes"][s]["views"]], 99)) for s, _ in SCENES]
    print(f"  Geomean scene P95: FlowGS={geomean(p95_scenes):.2f} ms (Grendel-Hist={geomean(gp95_scenes):.2f} ms, {geomean(gp95_scenes)/geomean(p95_scenes):.2f}x)")
    print(f"  Geomean scene P99: FlowGS={geomean(p99_scenes):.2f} ms (Grendel-Hist={geomean(gp99_scenes):.2f} ms, {geomean(gp99_scenes)/geomean(p99_scenes):.2f}x)")
    pf = np.sort(pooled["flowgs"])
    print(f"  Pooled 138-view FlowGS: P95={np.percentile(pf,95):.2f} ms, P99={np.percentile(pf,99):.2f} ms, 2nd-worst={pf[-2]:.2f} ms, max={pf[-1]:.2f} ms, <=16.67ms={np.mean(pf<=16.667)*100:.1f}%")
    for m_key in ["grendel_hist", "retinags", "lpt"]:
        arr = np.asarray(pooled[m_key])
        print(f"  Pooled 138-view {m_key:12s}: P95={np.percentile(arr,95):.2f} ms, P99={np.percentile(arr,99):.2f} ms, <=16.67ms={np.mean(arr<=16.667)*100:.1f}%")

    print("\n=== 6.2 BREAKDOWN & TRAFFIC (FIG 9) ===")
    for m_key in ["retinags", "grendel_hist", "flowgs"]:
        b = bd_summary[m_key]
        print(f"  {m_key:12s} 6-scene mean: tot={np.mean(b['tot']):.2f} (fe={np.mean(b['fe']):.2f}, pb={np.mean(b['pb']):.2f}, comm={np.mean(b['comm']):.2f}, be={np.mean(b['be']):.2f}, sw={np.mean(b['sw']):.2f}, ctrl={np.mean(b['ctrl']):.2f}) | MB={np.mean(tr_summary[m_key]):.2f}")
    print(f"  Lower bound 6-scene mean: {np.mean(tr_summary['lb']):.2f} MB (FlowGS/LB = {np.mean(tr_summary['flowgs'])/np.mean(tr_summary['lb']):.2f}x)")
    print(f"  FlowGS traffic reduction vs Grendel-Hist={(1-np.mean(tr_summary['flowgs'])/np.mean(tr_summary['grendel_hist']))*100:.1f}%, vs Retina={(1-np.mean(tr_summary['flowgs'])/np.mean(tr_summary['retinags']))*100:.1f}%")
    print(f"  Garden FlowGS vs Grendel-Hist traffic: {(1-tr_summary['flowgs'][1]/tr_summary['grendel_hist'][1])*100:.1f}% ({tr_summary['grendel_hist'][1]:.2f} -> {tr_summary['flowgs'][1]:.2f} MB)")
    print(f"  DrJohn FlowGS vs Retina traffic:  {(1-tr_summary['flowgs'][5]/tr_summary['retinags'][5])*100:.1f}% ({tr_summary['retinags'][5]:.2f} -> {tr_summary['flowgs'][5]:.2f} MB)")

    print("\n=== 6.3 ABLATION (FIG 10) ===")
    for m_key, m_disp in ab_methods:
        print(f"  {m_disp:8s}: P95_sp={[round(x,2) for x in ab_sp[m_key]]} | GM_P95={geomean(ab_sp[m_key]):.2f}x | GM_P99={geomean(ab_p99_sp[m_key]):.2f}x | GM_Med={geomean(ab_med_sp[m_key]):.2f}x | NormTr={[round(x,2) for x in ab_tr[m_key]]} (mean={np.mean(ab_tr[m_key]):.2f})")

    print("\n=== 6.6 OVERHEAD & WORST VIEW (TABLE III) ===")
    sync_kb = []
    sync_us = []
    merge_us = []
    kd_s = []
    worst = None
    for s_key, s_disp in SCENES:
        sc = data["scenes"][s_key]
        kd_s.append(sc["kd_build_time_s"])
        for v in sc["views"]:
            fg = v["methods"]["flowgs"]
            sync_kb.append(fg["sync_bytes"] / 1024.0)
            sync_us.append(fg["k1"]["t_sync_ms"] * 1000.0)
            merge_us.append(fg["k1"]["t_merge_ms"] * 1000.0)
            lat = fg["k1"]["total_ms"]
            if worst is None or lat > worst[0]:
                worst = (lat, s_disp, v)
    print(f"  Sync payload: {min(sync_kb):.2f} - {max(sync_kb):.2f} KB | Sync lat: {min(sync_us):.1f} - {max(sync_us):.1f} us")
    print(f"  Merge kernel: {min(merge_us):.1f} - {max(merge_us):.1f} us | KD build: {min(kd_s):.2f} - {max(kd_s):.2f} s")
    wlat, ws, wv = worst
    wf = wv["methods"]["flowgs"]["k1"]
    wg = wv["methods"]["grendel"]["k1"]["total_ms"]
    wr = wv["methods"]["retinags"]["k1"]["total_ms"]
    print(f"  Worst view: {ws} {wv['img_name']} | 1GPU={wv['single_orin_ms']:.2f}ms | FlowGS={wlat:.2f}ms (fe={wf['fe_ms']:.2f}, pb={wf['pb_ms']:.2f}, comm={wf['comm_ms']:.2f}, be={wf['be_compute_ms']:.2f}, sw={wf['sync_wait_ms']:.2f}, ctrl={wf['ctrl_merge_ms']:.2f}) | vs 1GPU={wv['single_orin_ms']/wlat:.2f}x, vs Grendel({wg:.2f})={wg/wlat:.2f}x, vs Retina({wr:.2f})={wr/wlat:.2f}x")


if __name__ == "__main__":
    main()
