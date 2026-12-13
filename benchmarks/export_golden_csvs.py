#!/usr/bin/env python3
"""Export Golden-Ratio CSVs (Figs. 8-12) and print evaluation summary from distributed e2e_and_ablation.json."""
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
    return float(np.exp(np.mean(np.log(np.maximum(arr, 1e-9)))))


def _mrec(v: dict, m_key: str) -> dict:
    return v["methods"][m_key] if "methods" in v else v[m_key]


def _lat_ms(v: dict, m_key: str) -> float:
    if m_key == "single":
        return float(v["single_orin_ms"])
    r = _mrec(v, m_key)
    return float(r["k1"]["total_ms"]) if "k1" in r else float(r["med_ms"])


def _bytes_mb(v: dict, m_key: str) -> float:
    return float(_mrec(v, m_key)["total_bytes_mb"])


def main():
    data = json.loads(JSON_PATH.read_text())

    # 1) Fig. 8(a): Median Throughput (FPS) across 6 scenes + GMean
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
        if s_key not in data["scenes"]:
            continue
        vs = data["scenes"][s_key]["views"]
        for m_key, m_disp in methods_8a:
            med_ms = float(np.median([_lat_ms(v, m_key) for v in vs]))
            fps = 1000.0 / max(1e-6, med_ms)
            fps_by_m[m_key].append(fps)
            rows_8a.append([s_disp, m_disp, f"{fps:.2f}"])
    for m_key, m_disp in methods_8a:
        if fps_by_m[m_key]:
            rows_8a.append(["GMean", m_disp, f"{geomean(fps_by_m[m_key]):.2f}"])
    with open(CSV_DIR / "fig8a_throughput.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_8a)

    # 2) Fig. 8(b): Pooled Latency CDF across all evaluated views
    rows_8b = [
        ["series", "Frame Latency (ms)"],
        ["__caption__", "(b) Frame Latency CDF (All Test Views)"],
        ["__ylabel__", "Cumulative Views (%)"],
        ["__xlim__", "0", "55"],
        ["__vline__", "16.67", "16.6 ms (60 FPS)", "right"],
    ]
    for m_key, m_disp in [("flowgs", "FlowGS"), ("grendel_hist", "Grendel-GS"), ("lpt", "LPT"), ("retinags", "RetinaGS")]:
        for s_key, _ in SCENES:
            if s_key not in data["scenes"]:
                continue
            for v in data["scenes"][s_key]["views"]:
                rows_8b.append([m_disp, f"{_lat_ms(v, m_key):.4f}"])
    with open(CSV_DIR / "fig8b_latency_cdf.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_8b)

    # 3) Fig. 9(a) & 9(b): Per-scene Latency Breakdown & Cross-Node Traffic
    rows_9a = [
        ["group", "major_group", "minor_group", "bar", "segment", "Mean Latency (ms)"],
        ["__caption__", "", "", "", "", "(a) End-to-End Frame Latency Breakdown"],
        ["__legend__", "", "", "", "", "R: RetinaGS   G: Grendel-GS   F: FlowGS"],
        ["__palette__", "", "", "", "", "#3B82F6 #F59E0B #EF4444 #10B981 #64748B"],
    ]
    rows_9b = [["group", "label", "Traffic (MB/frame)"], ["__caption__", "", "(b) Cross-Node Traffic"]]
    for s_key, s_disp in SCENES:
        if s_key not in data["scenes"]:
            continue
        vs = data["scenes"][s_key]["views"]
        for m_key, tag, disp in [("retinags", "R", "RetinaGS"), ("grendel_hist", "G", "Grendel-GS"), ("flowgs", "F", "FlowGS")]:
            fe = float(np.mean([_mrec(v, m_key).get("fe_ms", _mrec(v, m_key).get("k1", {}).get("fe_ms", 0.0)) for v in vs]))
            pb_cm = float(np.mean([_mrec(v, m_key).get("pb_comm_ms", _mrec(v, m_key).get("k1", {}).get("pb_ms", 0.0) + _mrec(v, m_key).get("k1", {}).get("comm_ms", 0.0)) for v in vs]))
            be = float(np.mean([_mrec(v, m_key).get("be_ms", _mrec(v, m_key).get("k1", {}).get("be_compute_ms", 0.0)) for v in vs]))
            mg = float(np.mean([_mrec(v, m_key).get("merge_ms", _mrec(v, m_key).get("k1", {}).get("ctrl_merge_ms", 0.0)) for v in vs]))
            for seg_name, seg_val in [("Frontend", fe), ("Pre-blend+Comm", pb_cm), ("Backend", be), ("Sync/Merge", mg)]:
                rows_9a.append([f"{s_disp}-{tag}", s_disp, tag, "Latency", seg_name, f"{seg_val:.3f}"])
            rows_9b.append([s_disp, disp, f"{float(np.mean([_bytes_mb(v, m_key) for v in vs])):.2f}"])
    with open(CSV_DIR / "fig9a_breakdown.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_9a)
    with open(CSV_DIR / "fig9b_traffic.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_9b)

    # 4) Fig. 10: Progressive Ablation (P95 Speedup + Norm. Traffic)
    ab_methods = [
        ("grendel_hist", "Base"),
        ("b0_interleave", "+Interl."),
        ("m1_amort", "+Hybrid"),
        ("m1_pipe", "+Pipe"),
        ("flowgs", "FlowGS"),
    ]
    rows_10_sp = [["group", "label", "P95 Speedup"]]
    rows_10_tr = [["group", "label", "Norm. Traffic"]]
    for s_key, s_disp in SCENES:
        if s_key not in data["scenes"]:
            continue
        vs = data["scenes"][s_key]["views"]
        if not all(("methods" in vs[0] and mk in vs[0]["methods"]) or mk in vs[0] for mk, _ in ab_methods):
            continue
        base_p95 = float(np.percentile([_lat_ms(v, "grendel_hist") for v in vs], 95))
        base_mb = float(np.mean([_bytes_mb(v, "grendel_hist") for v in vs]))
        for mk, disp in ab_methods:
            p95 = float(np.percentile([_lat_ms(v, mk) for v in vs], 95))
            mb = float(np.mean([_bytes_mb(v, mk) for v in vs]))
            rows_10_sp.append([s_disp, disp, f"{base_p95 / max(1e-6, p95):.3f}"])
            rows_10_tr.append([s_disp, disp, f"{mb / max(1e-6, base_mb):.3f}"])
    with open(CSV_DIR / "fig10_ablation_speedup.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_10_sp)
    with open(CSV_DIR / "fig10_ablation_traffic.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_10_tr)

    # 5) Table 2 & Sec. 6.3 Audits: FP32-vs-FP16 Error Decomposition, Over-Selection & Fallback Audit
    rows_audit = [
        [
            "Scene", "Views", "FlowGS_FP16_PSNR", "FlowGS_FP32Patch_PSNR", "FlowGS_vsRef_dB",
            "Fallback_Pct", "Overselect_Group_Pct", "Overselect_Excess_MB",
        ]
    ]
    for s_key, s_disp in SCENES:
        if s_key not in data["scenes"]:
            continue
        vs = data["scenes"][s_key]["views"]
        fg_psnr = float(np.mean([_mrec(v, "flowgs").get("psnr_gt", 0.0) for v in vs]))
        fg_ref = float(np.mean([_mrec(v, "flowgs").get("psnr_vs_ref", 0.0) for v in vs]))
        fp32_psnr = float(np.mean([
            _mrec(v, "flowgs_fp32_patch").get("psnr_gt", fg_psnr)
            if ("flowgs_fp32_patch" in v or ("methods" in v and "flowgs_fp32_patch" in v["methods"]))
            else fg_psnr
            for v in vs
        ]))
        fb_sum = sum(_mrec(v, "flowgs").get("fallback_isect_count", 0) for v in vs)
        cand_sum = max(1, sum(_mrec(v, "flowgs").get("patch_cand_isect_count", 0) for v in vs))
        ov_sum = sum(_mrec(v, "flowgs").get("overselect_groups", 0) for v in vs)
        rem_sum = max(1, sum(_mrec(v, "flowgs").get("total_remote_groups", 0) for v in vs))
        ov_mb = float(np.mean([_mrec(v, "flowgs").get("overselect_excess_bytes", 0.0) / 1e6 for v in vs]))
        rows_audit.append([
            s_disp, str(len(vs)), f"{fg_psnr:.3f}", f"{fp32_psnr:.3f}", f"{fg_ref:.2f}",
            f"{100.0 * fb_sum / cand_sum:.2f}", f"{100.0 * ov_sum / rem_sum:.2f}", f"{ov_mb:.3f}",
        ])
    with open(CSV_DIR / "table2_error_decomp_audit.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_audit)
    print(f"[DONE] Exported paper CSV summaries & audits to {CSV_DIR}")


if __name__ == "__main__":
    main()
