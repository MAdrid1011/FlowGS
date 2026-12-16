#!/usr/bin/env python3
"""Export Golden-Ratio CSVs (Figs. 8-12) and print evaluation summary from distributed e2e_and_ablation.json."""
from __future__ import annotations

import argparse
import sys
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flowgs.metrics import concurrent_summary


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
    return v[m_key]


def _lat_ms(v: dict, m_key: str) -> float:
    if m_key == "single":
        return float(v["single_orin_ms"])
    return float(v[m_key]["med_ms"])


def _bytes_mb(v: dict, m_key: str) -> float:
    return float(_mrec(v, m_key)["total_bytes_mb"])


def export_traces(data, directory):
    """Check raw timing populations before writing any summary files."""
    concurrent = [["scene", "method", "partition", "k", "num_batches", "num_requests", "unique_views",
                   "req_p95_ms", "req_p99_ms", "batch_p95_ms", "batch_p99_ms"]]
    fields = ["frame_ms", "slowest_rank", "predicted_patch_groups", "candidate_tiles", "n_migrated",
              "migrated_core_patches", "forecast_bytes", "interval_bytes", "return_bytes",
              "return_payload_bytes", "total_bytes", "payload_bytes", "route_apply_ms"]
    trials = [["scene", "view", "method", "trial", "partition", "route_replay", *fields]]
    for scene, info in data["scenes"].items():
        reference = None
        for method, row in info["concurrent"].items():
            summary = concurrent_summary(row["requests"])
            for key in concurrent[0][4:]:
                if not np.isclose(row[key], summary[key], rtol=1e-10, atol=1e-10):
                    raise ValueError(f"{scene}/{method}: inconsistent {key}")
            ids = [[r["view_idx"] for r in b] for b in row["requests"]]
            if row["concurrent_k"] != summary["concurrent_k"] or (reference is not None and reference != ids):
                raise ValueError(f"{scene}/{method}: mismatched request windows")
            reference = ids
            concurrent.append([scene, method, row["partition_policy"], summary["concurrent_k"],
                               *(summary[k] for k in concurrent[0][4:])])
        for v in info["views"]:
            for name, row in v.items():
                if not isinstance(row, dict) or "trial_audit" not in row:
                    continue
                for i, t in enumerate(row["trial_audit"]):
                    expected = 4096 if row["patch_dtype"] == "torch.float32" else 2048
                    if (t["return_payload_bytes"] != t["n_migrated"] * expected
                            or t["frame_ms"] != max(t["rank_ms"])
                            or (not row["route_replay"] and t["n_migrated"] > t["candidate_tiles"])):
                        raise ValueError(f"{scene}/{name}: invalid timing or migration audit")
                    trials.append([scene, v["view_idx"], name, i, row["partition_policy"],
                                   row["route_replay"], *(t[f] for f in fields)])
    for name, rows in (("concurrent_latency", concurrent), ("trial_audit", trials)):
        with (directory / f"{name}.csv").open("w", newline="") as f:
            csv.writer(f).writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results/e2e_and_ablation.json")
    parser.add_argument("--csv-dir", type=Path)
    parser.add_argument("--md-out", type=Path, help="Optional Markdown summary table output (default: <input_dir>/E2E_SUMMARY.md)")
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    if data.get("schema") != "flowgs-distributed-v2" or not data.get("runtime_sha256"):
        parser.error("Expected a flowgs-distributed-v2 JSON with raw trial records.")
    CSV_DIR = args.csv_dir or args.input.parent / "csv"
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    export_traces(data, CSV_DIR)

    # 1) Fig. 8(a): Median Throughput (FPS) across 6 scenes + GMean
    methods_8a = [
        ("single", "Single-Orin"),
        ("retinags", "RetinaGS"),
        ("lpt", "LPT"),
        ("grendel_hist", "Grendel-GS"),
        ("grendel", "Count-2D"),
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
    for m_key, m_disp in [("flowgs", "FlowGS"), ("grendel", "Count-2D"), ("grendel_hist", "Grendel-GS"), ("lpt", "LPT"), ("retinags", "RetinaGS")]:
        for s_key, _ in SCENES:
            if s_key not in data["scenes"]:
                continue
            for v in data["scenes"][s_key]["views"]:
                rows_8b.append([m_disp, f"{_lat_ms(v, m_key):.4f}"])
    with open(CSV_DIR / "fig8b_latency_cdf.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_8b)

    # 3) Fig. 9(a) & 9(b): Per-scene Latency Breakdown, Cross-Node Traffic & Lower Bound
    rows_9a = [
        ["group", "major_group", "minor_group", "bar", "segment", "Mean Latency (ms)"],
        ["__caption__", "", "", "", "", "(a) End-to-End Frame Latency Breakdown"],
        ["__legend__", "", "", "", "", "R: RetinaGS   G: Grendel-GS   F: FlowGS"],
        ["__palette__", "", "", "", "", "#3B82F6 #F59E0B #EF4444 #10B981 #64748B"],
    ]
    rows_9b = [["group", "label", "Traffic (MB/frame)"], ["__caption__", "", "(b) Cross-Node Traffic"]]
    rows_9b_lb = [["group", "label", "Lower Bound (MB)"]]
    for s_key, s_disp in SCENES:
        if s_key not in data["scenes"]:
            continue
        vs = data["scenes"][s_key]["views"]
        for m_key, tag, disp in [("retinags", "R", "RetinaGS"), ("grendel_hist", "G", "Grendel-GS"), ("flowgs", "F", "FlowGS")]:
            fe = float(np.mean([v[m_key]["fe_ms"] for v in vs]))
            pb = float(np.mean([v[m_key].get("pb_ms", 0.0) for v in vs]))
            cm = float(np.mean([v[m_key].get("comm_ms", v[m_key].get("pb_comm_ms", 0.0) - v[m_key].get("pb_ms", 0.0)) for v in vs]))
            be = float(np.mean([v[m_key]["be_ms"] for v in vs]))
            sw = float(np.mean([v[m_key].get("sync_wait_ms", v[m_key].get("merge_ms", 0.0)) for v in vs]))
            for seg_name, seg_val in [("Frontend", fe), ("Pre-blend", pb), ("Comm.", max(0.0, cm)), ("Backend", be), ("Sync/Wait", sw)]:
                rows_9a.append([f"{s_disp}-{tag}", s_disp, tag, "Latency", seg_name, f"{seg_val:.3f}"])
            rows_9b.append([s_disp, disp, f"{float(np.mean([_bytes_mb(v, m_key) for v in vs])):.2f}"])
        lb_vals = [float(v["flowgs"].get("theoretical_min_mb", 0.0)) for v in vs]
        if any(x > 0.0 for x in lb_vals):
            rows_9b_lb.append([s_disp, "Theoretical Min", f"{float(np.mean(lb_vals)):.2f}"])
    with open(CSV_DIR / "fig9a_breakdown.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_9a)
    with open(CSV_DIR / "fig9b_traffic.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_9b)
    if len(rows_9b_lb) > 1:
        with open(CSV_DIR / "fig9b_lower_bound.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_9b_lb)

    # 4) Fig. 10 (Paper Fig. 12): Clean 6-step decoupled ablation normalized to Spatial Base (b0_interleave),
    #    including Sched-Only (staged pure-splat dynamic scheduling without hybrid) and fixed-W=4 sync (+Pipe-S).
    ab_paper = [
        ("b0_interleave", "Base"),
        ("m2_sched_only", "+Sched"),
        ("m1_amort", "+Hybrid"),
        ("m1_pipe_sync", "+Pipe-S"),
        ("m1_pipe", "+Pipe"),
        ("flowgs", "FlowGS"),
    ]
    rows_10_sp = [["group", "label", "P95 Speedup"]]
    rows_10_tr = [["group", "label", "Norm. Traffic"]]
    for s_key, s_disp in SCENES:
        if s_key not in data["scenes"]:
            continue
        vs = data["scenes"][s_key]["views"]
        if not vs or not all(mk in vs[0] for mk, _ in ab_paper):
            continue
        base_p95 = float(np.percentile([_lat_ms(v, "b0_interleave") for v in vs], 95))
        base_mb = float(np.mean([_bytes_mb(v, "b0_interleave") for v in vs]))
        for mk, disp in ab_paper:
            p95 = float(np.percentile([_lat_ms(v, mk) for v in vs], 95))
            mb = float(np.mean([_bytes_mb(v, mk) for v in vs]))
            rows_10_sp.append([s_disp, disp, f"{base_p95 / max(1e-6, p95):.3f}"])
            rows_10_tr.append([s_disp, disp, f"{mb / max(1e-6, base_mb):.3f}"])
    with open(CSV_DIR / "fig10_ablation_speedup.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_10_sp)
    with open(CSV_DIR / "fig10_ablation_traffic.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_10_tr)

    ab_ctrl = [
        ("grendel", "Count-2D"),
        ("b0_interleave", "Base"),
        ("b0_hybrid2d", "+Hybrid2D"),
        ("m2_sched_only", "+Sched-Only"),
        ("m1_amort", "+Hybrid"),
        ("m1_pipe_sync", "+Pipe-Sync"),
        ("m1_pipe", "+Pipe"),
        ("m2_skip", "+Skip"),
        ("m2_beta1", "+Beta1.0"),
        ("m2_agnostic", "Agnostic"),
        ("flowgs", "FlowGS"),
    ]
    rows_ctrl = [["scene", "config", "med_ms", "p95_ms", "traffic_mb", "pred_r2"]]
    for s_key, s_disp in SCENES:
        if s_key not in data["scenes"]:
            continue
        vs = data["scenes"][s_key]["views"]
        if not vs:
            continue
        for mk, disp in ab_ctrl:
            if mk not in vs[0]:
                continue
            ms_vals = [_lat_ms(v, mk) for v in vs]
            mb_vals = [_bytes_mb(v, mk) for v in vs]
            r2_vals = [float(_mrec(v, mk).get("pred_r2", 0.0)) for v in vs if float(_mrec(v, mk).get("pred_r2", 0.0)) > 0.0]
            rows_ctrl.append([
                s_disp, disp,
                f"{float(np.median(ms_vals)):.3f}",
                f"{float(np.percentile(ms_vals, 95)):.3f}",
                f"{float(np.mean(mb_vals)):.3f}",
                f"{float(np.mean(r2_vals)):.4f}" if r2_vals else "",
            ])
    if len(rows_ctrl) > 1:
        with open(CSV_DIR / "ablation_controlled.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_ctrl)

    # 5) Fig. 11 (Paper Fig. 12): Single-Stage Hybrid Selection (Raw-Count vs. Amortized) & Worst-View Fallback
    def _fb_pct(v: dict, m_key: str) -> float:
        r = _mrec(v, m_key)
        cand = max(1, int(r.get("patch_cand_isect_count", 0)))
        return 100.0 * float(r.get("fallback_isect_count", 0)) / cand

    rows_11a_tr = [["group", "label", "Traffic (MB/frame)"]]
    rows_11a_fb = [["group", "label", "Fallback (%)"]]
    rows_11b_tr = [["group", "label", "Traffic (MB/frame)"]]
    rows_11b_fb = [["group", "label", "Fallback (%)"]]
    for s_key, s_disp in SCENES:
        if s_key not in data["scenes"]:
            continue
        vs = data["scenes"][s_key]["views"]
        if not vs or not all(mk in vs[0] for mk in ("grendel", "m1_raw", "m1_amort")):
            continue
        for mk, disp in [("grendel", "Count-2D"), ("m1_raw", "Raw-Count"), ("m1_amort", "Amortized")]:
            rows_11a_tr.append([s_disp, disp, f"{float(np.mean([_bytes_mb(v, mk) for v in vs])):.2f}"])
        fb_list = [_fb_pct(v, "m1_amort") for v in vs]
        rows_11a_fb.append([s_disp, "Fallback (%)", f"{float(np.mean(fb_list)):.2f}"])
        w_idx = int(np.argmax(fb_list))
        wv = vs[w_idx]
        for mk, disp in [("grendel", "Count-2D"), ("m1_raw", "Raw-Count"), ("m1_amort", "Amortized")]:
            rows_11b_tr.append([s_disp, disp, f"{_bytes_mb(wv, mk):.2f}"])
        rows_11b_fb.append([s_disp, "Peak Fallback (%)", f"{fb_list[w_idx]:.2f}"])
    if len(rows_11a_tr) > 1:
        with open(CSV_DIR / "fig11a_m1_traffic.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_11a_tr)
        with open(CSV_DIR / "fig11a_m1_fallback.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_11a_fb)
        with open(CSV_DIR / "fig11b_m1_worst_traffic.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_11b_tr)
        with open(CSV_DIR / "fig11b_m1_worst_fallback.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_11b_fb)

    # 6) Fig. 12 (Paper Fig. 13): Stage-0 Predictor R^2 (beta=0.25 vs. beta=1.0), Extra Offload Traffic & Tail CDF
    rows_12a_r2 = [["group", "label", "Pred. R^2"]]
    rows_12a_r2_b1 = [["group", "label", "Pred. R^2"]]
    rows_12a_ov = [["group", "label", "Extra Traffic (%)"]]
    rows_12b_cdf = [["series", "Frame Latency (ms)"]]
    for s_key, s_disp in SCENES:
        if s_key not in data["scenes"]:
            continue
        vs = data["scenes"][s_key]["views"]
        if not vs or not all(mk in vs[0] for mk in ("m2_skip", "m2_agnostic", "flowgs")):
            continue
        r2_vals = [float(v["flowgs"].get("pred_r2", 0.0)) for v in vs if float(v["flowgs"].get("pred_r2", 0.0)) > 0.0]
        if r2_vals:
            rows_12a_r2.append([s_disp, "R^2 (beta=0.25)", f"{float(np.mean(r2_vals)):.3f}"])
        if "m2_beta1" in vs[0]:
            r2_b1 = [float(v["m2_beta1"].get("pred_r2", 0.0)) for v in vs if float(v["m2_beta1"].get("pred_r2", 0.0)) > 0.0]
            if r2_b1:
                rows_12a_r2_b1.append([s_disp, "R^2 (beta=1.0)", f"{float(np.mean(r2_b1)):.3f}"])
        base_sk = float(np.mean([_bytes_mb(v, "m2_skip") for v in vs]))
        ag_mb = float(np.mean([_bytes_mb(v, "m2_agnostic") for v in vs]))
        pf_mb = float(np.mean([_bytes_mb(v, "flowgs") for v in vs]))
        rows_12a_ov.append([s_disp, "Splat-Agnostic", f"{(ag_mb / max(1e-6, base_sk) - 1.0) * 100.0:.2f}"])
        rows_12a_ov.append([s_disp, "Patch-First", f"{(pf_mb / max(1e-6, base_sk) - 1.0) * 100.0:.2f}"])
    for mk, disp in [("flowgs", "Patch-First"), ("m2_beta1", "beta=1.0"), ("m2_agnostic", "Splat-Agnostic"), ("m2_skip", "No-Offload")]:
        for s_key, _ in SCENES:
            if s_key not in data["scenes"]:
                continue
            vs = data["scenes"][s_key]["views"]
            if not vs or mk not in vs[0]:
                continue
            for v in vs:
                rows_12b_cdf.append([disp, f"{_lat_ms(v, mk):.4f}"])
    if len(rows_12a_r2) > 1:
        with open(CSV_DIR / "fig12a_m2_r2.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_12a_r2)
    if len(rows_12a_r2_b1) > 1:
        with open(CSV_DIR / "fig12a_m2_r2_beta1.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_12a_r2_b1)
    if len(rows_12a_ov) > 1:
        with open(CSV_DIR / "fig12a_m2_overhead.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_12a_ov)
    if len(rows_12b_cdf) > 1:
        with open(CSV_DIR / "fig12b_m2_tail_cdf.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows_12b_cdf)

    # 7) Table 2 & Sec. 6.3 Audits: FP32-vs-FP16 Error Decomposition, Over-Selection & Fallback Audit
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
        if not vs or not all(v["flowgs"]["overselection_audited"] and "flowgs_fp32_patch" in v
                             and "psnr_gt" in v["flowgs"] and "psnr_gt" in v["flowgs_fp32_patch"] for v in vs):
            continue
        fg_psnr = float(np.mean([v["flowgs"]["psnr_gt"] for v in vs]))
        fg_ref = float(np.mean([v["flowgs"]["psnr_vs_ref"] for v in vs]))
        fp32_psnr = float(np.mean([v["flowgs_fp32_patch"]["psnr_gt"] for v in vs]))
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
    (CSV_DIR / "source.json").write_text(json.dumps(
        {key: data[key] for key in ("schema", "runtime_sha256", "world_size", "config")}, indent=2))

    # 8) Markdown Summary Table (directly comparable to Paper Table 3 & Sec. 6.2)
    md_path = args.md_out or (args.input.parent / "E2E_SUMMARY.md")
    md_lines = [
        f"# FlowGS End-to-End Evaluation Summary (`world_size={data.get('world_size', '?')}`)",
        "",
        "| Method | Geomean FPS | Geomean Scene P95 (ms) | Pooled P95 (ms) | 60-FPS SLO (%) | Mean Traffic (MB) | Avg PSNR (dB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m_key, m_disp in methods_8a:
        sc_fps, sc_p95, all_lats, all_mb, all_psnr = [], [], [], [], []
        for s_key, _ in SCENES:
            if s_key not in data["scenes"]:
                continue
            vs = data["scenes"][s_key]["views"]
            if not vs or (m_key != "single" and m_key not in vs[0]):
                continue
            lats = [_lat_ms(v, m_key) for v in vs]
            sc_fps.append(1000.0 / max(1e-6, float(np.median(lats))))
            sc_p95.append(float(np.percentile(lats, 95)))
            all_lats.extend(lats)
            if m_key != "single":
                all_mb.append(float(np.mean([_bytes_mb(v, m_key) for v in vs])))
                if "psnr_gt" in vs[0][m_key]:
                    all_psnr.append(float(np.mean([v[m_key]["psnr_gt"] for v in vs])))
        if not sc_fps:
            continue
        slo = float(np.mean(np.asarray(all_lats) <= 16.6667) * 100.0)
        mb_str = "--" if not all_mb else f"{float(np.mean(all_mb)):.2f}"
        psnr_str = "--" if not all_psnr else f"{float(np.mean(all_psnr)):.2f}"
        md_lines.append(
            f"| {m_disp} | {geomean(sc_fps):.1f} | {geomean(sc_p95):.2f} | "
            f"{float(np.percentile(all_lats, 95)):.2f} | {slo:.1f} | {mb_str} | {psnr_str} |"
        )
    if len(rows_audit) > 1:
        md_lines.extend([
            "",
            "## Quality & Over-Selection Audit",
            "",
            "| " + " | ".join(rows_audit[0]) + " |",
            "|" + "|".join(["---"] + ["---:"] * (len(rows_audit[0]) - 1)) + "|",
        ])
        for r in rows_audit[1:]:
            md_lines.append("| " + " | ".join(r) + " |")
    md_path.write_text("\n".join(md_lines) + "\n")
    print(f"[DONE] Exported paper CSV summaries to {CSV_DIR} and Markdown table to {md_path}")


if __name__ == "__main__":
    main()
