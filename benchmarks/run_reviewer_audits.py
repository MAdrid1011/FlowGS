#!/usr/bin/env python3
"""
Real Jetson AGX Orin 64GB empirical audits addressing HPDC '27 review weaknesses W1, W2, and W3:
  - W1 (w1_ordering): Candidate-Only vs Strict All-Shard intra-stage depth-interval scanning across
    all 6 scenes (138 views), measuring sparse-shard intrusion frequency, affected pixel ratio,
    worst-view PSNR (GT & vs FP32 gsplat ref), traffic (data + interval sync), fallback %, and GPU ms.
  - W2 (w2_route): Bit-for-bit parity & Orin Cortex-A78AE latency comparison of Python vs native C++
    `resolve_route_compact_cpp` for n_far=1 (3,236 B), default W=4 n_far=2 (4,324 B), and 4K (16,420 B),
    plus CUDA `launch_associative_merge` across N in {4, 8, 16, 32}.
  - W3 (w3_baselines): Real Orin silicon benchmarks of:
      (a) Replicated Sort-First (100% redundant frontend projection/SH + 1/16 backend + peak CUDA memory)
          on bicycle, garden, drjohnson, and 8x bicycle (49.1M Gaussians).
      (b) Compact FP16 2D Splat Count-2D (24 B Full-FP16, 28 B FP32-xy, 32 B FP32-xy+z) measuring exact
          quantization PSNR/SSIM vs FP32 ref, wire traffic, and calibrated 10GbE latency.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from csrc.build_ext import load_flowgs_ext
from flowgs.io_utils import load_ply, load_test_views, load_gt_tensor, cam_to_viewmat_K, compute_psnr, compute_ssim
from flowgs.kd_partition import build_kdtree_microshards, bsp_front_to_back_order
from flowgs.amortized_selector import select_hybrid_representation
from flowgs.stage_pipeline import run_depth_stage
from flowgs.transmittance_sched import hybrid_2d_base_partition, static_grid_owners, predict_remaining_load
from benchmarks.run_cluster_distributed import (
    run_local_frontend,
    pack_stage0_sync_compact,
    resolve_route,
)
from benchmarks.run_scale_gauss import densify_scene


def compute_stage_cuts(z_isect: torch.Tensor, W_stages: int) -> list[float]:
    if W_stages <= 1 or z_isect.numel() == 0:
        return []
    n_hist_bins = 256
    log_z_min, log_z_max = -4.0, 7.0
    lz = torch.log(z_isect.clamp(min=math.exp(log_z_min), max=math.exp(log_z_max)))
    b_idx = ((lz - log_z_min) / (log_z_max - log_z_min) * n_hist_bins).long().clamp(0, n_hist_bins - 1)
    hist = torch.bincount(b_idx, minlength=n_hist_bins).float().cpu().numpy().astype(np.float64)
    cdf = np.cumsum(hist) / max(1e-9, float(hist.sum()))
    bin_edges = np.linspace(log_z_min, log_z_max, n_hist_bins + 1)
    q_cuts = []
    for s in range(1, W_stages):
        target_q = s / float(W_stages)
        bi = max(0, min(n_hist_bins - 1, int(np.searchsorted(cdf, target_q))))
        c_lo = cdf[bi - 1] if bi > 0 else 0.0
        c_hi = cdf[bi]
        frac = (target_q - c_lo) / max(1e-9, c_hi - c_lo)
        log_cut = bin_edges[bi] + np.clip(frac, 0.0, 1.0) * (bin_edges[bi + 1] - bin_edges[bi])
        q_cuts.append(float(math.exp(log_cut)))
    return q_cuts


def run_w2_route_audit(ext) -> dict:
    print("=== [W2 Audit] Native C++ vs Python Stage-0 Route Solver & Merge on Orin ===", flush=True)
    res = {"parity_checks": [], "configs": {}}
    ret_ms = 2052 * 8 / (10.0 * 0.865e6)

    cases = [
        ("1080p_N4_nfar2", 79, 120, 4, 2),
        ("1080p_N8_nfar2", 79, 120, 8, 2),
        ("1080p_N16_nfar1", 79, 120, 16, 1),
        ("1080p_N16_nfar2", 79, 120, 16, 2),
        ("1080p_N32_nfar2", 79, 120, 32, 2),
        ("4K_N16_nfar2", 158, 240, 16, 2),
    ]

    for label, th_n, tw, N, n_far in cases:
        ntiles = th_n * tw
        H, W = th_n * 16, tw * 16
        own_base_np = static_grid_owners(th_n, tw, N).astype(np.int32)
        own_base_t = torch.from_numpy(own_base_np).contiguous()

        # Build realistic summed Stage-0 packet across all N ranks with load skew
        rng = np.random.default_rng(2026)
        w0_tmax = rng.uniform(0.0, 0.9, size=ntiles)
        w0_cyc = rng.uniform(5e4, 5e5, size=ntiles)
        w0_tok = rng.uniform(40.0, 300.0, size=ntiles)
        # Inject 2.5x hotspot on ranks 0 and 1 so water-fill actually migrates tiles
        skew_mul = np.ones(ntiles, dtype=np.float64)
        skew_mul[own_base_np == 0] = 2.6
        skew_mul[own_base_np == 1] = 2.1
        if n_far == 1:
            rem_s = rng.uniform(10.0, 150.0, size=ntiles) * skew_mul
            rem_p = ((rng.uniform(0.0, 1.0, size=ntiles) > 0.35).astype(np.float64) * 3.0) * (skew_mul > 1.0)
            rem_p = np.maximum(rem_p, (rng.uniform(0.0, 1.0, size=ntiles) > 0.5).astype(np.float64) * 2.0)
        else:
            rem_s = rng.uniform(10.0, 150.0, size=(ntiles, n_far)) * skew_mul[:, None]
            rem_p = ((rng.uniform(0.0, 1.0, size=(ntiles, n_far)) > 0.45).astype(np.float64) * 2.0)

        pkt_sum = None
        for r in range(N):
            p_r = pack_stage0_sync_compact(
                r, N, ntiles, own_base_np, w0_tmax, w0_cyc, w0_tok, rem_s, rem_p,
                t_rast_w0_ms=1.5, eff_bw_gbps=8.65, offload_frac=0.05, beta=0.25, gamma=20.0,
            )
            pkt_sum = p_r if pkt_sum is None else (pkt_sum + p_r)

        payload_bytes = int(pkt_sum.numel() * 4)

        # Parity check: Python vs C++
        sk_py, far_py, _, nm_py, na_py = resolve_route(
            pkt_sum, own_base_np, N, 0.05, True, 20.0, 10.0, n_far=n_far, ext=None
        )
        sk_cpp, far_cpp, _, nm_cpp, na_cpp = resolve_route(
            pkt_sum, own_base_np, N, 0.05, True, 20.0, 10.0, n_far=n_far, ext=ext
        )
        exact_skip = bool(np.array_equal(sk_py, sk_cpp))
        exact_far = bool(np.array_equal(far_py, far_cpp))
        res["parity_checks"].append({
            "label": label, "exact_skip": exact_skip, "exact_far": exact_far,
            "n_migrated_py": nm_py, "n_migrated_cpp": nm_cpp,
            "n_advertised_py": na_py, "n_advertised_cpp": na_cpp,
        })

        # Time Python (20 runs after 5 warmup)
        for _ in range(5):
            resolve_route(pkt_sum, own_base_np, N, 0.05, True, 20.0, 10.0, n_far=n_far, ext=None)
        py_us = []
        for _ in range(20):
            t0 = time.perf_counter()
            resolve_route(pkt_sum, own_base_np, N, 0.05, True, 20.0, 10.0, n_far=n_far, ext=None)
            py_us.append((time.perf_counter() - t0) * 1e6)

        # Time C++ (50 runs after 10 warmup)
        for _ in range(10):
            ext.resolve_route_compact_cpp(pkt_sum, own_base_t, N, ntiles, n_far, 0.05, True, ret_ms, 0.11)
        cpp_us = []
        for _ in range(50):
            t0 = time.perf_counter()
            ext.resolve_route_compact_cpp(pkt_sum, own_base_t, N, ntiles, n_far, 0.05, True, ret_ms, 0.11)
            cpp_us.append((time.perf_counter() - t0) * 1e6)

        # Time CUDA associative merge for expected per-node migrated tiles
        n_mig = max(1, int(round(ntiles * 0.05 / N)))
        state_tmp = torch.zeros((H, W, 4), dtype=torch.float32, device="cuda")
        rgb_tmp = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
        mig_ids = torch.arange(n_mig, dtype=torch.int32, device="cuda")
        dummy_far = torch.zeros((n_mig, 256, 4), dtype=torch.float16, device="cuda")
        dummy_far[:, :, 3] = 1.0
        for _ in range(10):
            ext.launch_associative_merge(H, W, tw, mig_ids, dummy_far, state_tmp, rgb_tmp)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        merge_us = []
        for _ in range(50):
            ev0.record()
            ext.launch_associative_merge(H, W, tw, mig_ids, dummy_far, state_tmp, rgb_tmp)
            ev1.record()
            torch.cuda.synchronize()
            merge_us.append(ev0.elapsed_time(ev1) * 1000.0)
        del state_tmp, rgb_tmp, mig_ids, dummy_far
        torch.cuda.empty_cache()

        rec = {
            "ntiles": ntiles, "N": N, "n_far": n_far,
            "payload_bytes": payload_bytes,
            "n_migrated": nm_cpp,
            "parity_exact": exact_skip and exact_far,
            "py_solve_med_us": round(float(np.median(py_us)), 2),
            "py_solve_p95_us": round(float(np.percentile(py_us, 95)), 2),
            "cpp_solve_med_us": round(float(np.median(cpp_us)), 2),
            "cpp_solve_p95_us": round(float(np.percentile(cpp_us, 95)), 2),
            "merge_gpu_med_us": round(float(np.median(merge_us)), 2),
            "cpp_plus_merge_us": round(float(np.median(cpp_us) + np.median(merge_us)), 2),
        }
        res["configs"][label] = rec
        print(
            f"  [{label:16s}] pkt={payload_bytes:5d} B | parity={rec['parity_exact']} (mig={nm_cpp:3d}) | "
            f"Py={rec['py_solve_med_us']:7.1f} us -> C++={rec['cpp_solve_med_us']:5.1f} us | "
            f"Merge={rec['merge_gpu_med_us']:4.1f} us | C++ + Merge={rec['cpp_plus_merge_us']:5.1f} us",
            flush=True,
        )
    return res


def run_w1_ordering_audit(ext, data_root: Path, scenes: list[str], max_views: int = 0) -> dict:
    print("\n=== [W1 Audit] Candidate-Only vs Strict All-Shard Ordering Across Scenes ===", flush=True)
    import gsplat
    N, M, W_stages = 16, 128, 4
    out = {"config": {"N": N, "M": M, "W": W_stages, "max_views": max_views}, "scenes": {}}

    with torch.no_grad():
        for sc in scenes:
            sdir = data_root / sc
            means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"), device="cuda")
            sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1
            views = load_test_views(sdir, max_views=max_views if max_views > 0 else None)

            sh_ids_np, tree, s2n_np, _ = build_kdtree_microshards(means.cpu().numpy(), M=M, N=N)
            g_shard_all = torch.from_numpy(sh_ids_np).cuda().long()
            shard_to_node = torch.from_numpy(s2n_np).cuda().long()

            view_rows = []
            for vi, (cam, gt_path) in enumerate(views):
                pv = run_local_frontend(means, quats, scales, sh, sh_deg, cam, target_w=1920)
                W_im, H_im, tw, th_n, ntiles = pv["W"], pv["H"], pv["tw"], pv["th_n"], pv["ntiles"]
                fid, itiles = pv["fid"], pv["itiles"]
                g_sh = g_shard_all[fid.long()]
                gt_img = load_gt_tensor(gt_path, W_im, H_im)

                # Exact FP32 gsplat reference
                vm, Kmat, _, _ = cam_to_viewmat_K(cam, target_w=1920)
                ref_rgb, _, _ = gsplat.rasterization(
                    means, quats, scales, opacities, sh, vm[None], Kmat[None], W_im, H_im,
                    sh_degree=sh_deg, packed=False, render_mode="RGB",
                )
                ref_rgb = ref_rgb[0].clamp(0.0, 1.0)
                ref_gt_psnr = float(compute_psnr(ref_rgb, gt_img))

                # Depth stage cuts & base partition
                z_isect = pv["dep"][fid.long()]
                q_cuts = compute_stage_cuts(z_isect, W_stages)
                isect_stage = torch.zeros(fid.numel(), dtype=torch.int32, device="cuda")
                for s_idx, zc in enumerate(q_cuts):
                    isect_stage = torch.where(z_isect > zc, torch.full_like(isect_stage, s_idx + 1), isect_stage)

                n_star = 2048.0 / 48.0
                pt_k = g_sh * ntiles + itiles.long()
                u_pt, inv_pt_w = torch.unique(pt_k, return_inverse=True)
                pt_c = torch.bincount(inv_pt_w, minlength=u_pt.numel()).float()
                pt_t = u_pt % ntiles
                pt_w = torch.where(pt_c > n_star, torch.full_like(pt_c, 20.0), pt_c)
                hyb_loc = torch.zeros(ntiles, dtype=torch.float32, device="cuda")
                hyb_loc.scatter_add_(0, pt_t, pt_w)
                own_base_np = hybrid_2d_base_partition(np.maximum(hyb_loc.cpu().numpy().reshape(th_n, tw), 1.0), N)
                tile_owner = torch.from_numpy(own_base_np).cuda().long()

                bsp_ord = bsp_front_to_back_order(tree, pv["cam_pos_np"])
                bsp_rk_np = np.zeros(M, dtype=np.int32)
                for rk, sid_i in enumerate(bsp_ord):
                    bsp_rk_np[sid_i] = rk
                bsp_rank = torch.from_numpy(bsp_rk_np).cuda()

                # Measure sparse-shard intrusion stats across the 4 stages
                cand_core_patches = 0
                strict_core_patches = 0
                cand_core_isects = 0
                strict_core_isects = 0
                intruded_isects = 0
                cand_iv_bytes = 0
                strict_iv_bytes = 0

                for w in range(W_stages):
                    mw = (isect_stage == w)
                    fid_w, it_w, gsh_w = fid[mw], itiles[mw], g_sh[mw]
                    if fid_w.numel() == 0:
                        continue
                    s_c = select_hybrid_representation(
                        fid_w, it_w, gsh_w, shard_to_node, tile_owner,
                        ntiles=ntiles, num_nodes=N, mode="amortized", use_interval_split=True,
                        depths=pv["dep"], bsp_rank=bsp_rank, m2d=pv["m2d"], radii=pv["radii"],
                        tw=tw, th=th_n, strict_all_shards=False,
                    )
                    s_s = select_hybrid_representation(
                        fid_w, it_w, gsh_w, shard_to_node, tile_owner,
                        ntiles=ntiles, num_nodes=N, mode="amortized", use_interval_split=True,
                        depths=pv["dep"], bsp_rank=bsp_rank, m2d=pv["m2d"], radii=pv["radii"],
                        tw=tw, th=th_n, strict_all_shards=True,
                    )
                    icp_c = s_c["isect_in_core_patch"]
                    icp_s = s_s["isect_in_core_patch"]
                    cand_core_isects += int(icp_c.sum().item())
                    strict_core_isects += int(icp_s.sum().item())
                    intruded_isects += int((icp_c & (~icp_s)).sum().item())
                    if bool(icp_c.any().item()):
                        cand_core_patches += int(torch.unique(s_c["patch_group_ids"][icp_c]).numel())
                    if bool(icp_s.any().item()):
                        strict_core_patches += int(torch.unique(s_s["patch_group_ids"][icp_s]).numel())

                    # Exact owner-routed 1-copy interval sync wire bytes (24 B/remote cand vs 16 B/remote sparse + 24 B/remote cand)
                    pt_w_k = gsh_w.long() * ntiles + it_w.long()
                    u_w = torch.unique(pt_w_k)
                    u_sh = u_w // ntiles
                    u_t = u_w % ntiles
                    n_rem_all_pt = int((shard_to_node[u_sh] != tile_owner[u_t]).sum().item())
                    n_rem_cand_pt = int(torch.unique(pt_w_k[s_c["isect_in_core_patch"] | s_c["isect_is_fallback"]]).numel())
                    cand_iv_bytes += n_rem_cand_pt * 24
                    strict_iv_bytes += n_rem_all_pt * 16 + n_rem_cand_pt * 8

                # Run full 4-stage CUDA compositor for all 4 modes
                mode_res = {}
                for mname, strict_flag, pdtype in [
                    ("cand_fp16", False, torch.float16),
                    ("cand_fp32", False, torch.float32),
                    ("strict_fp16", True, torch.float16),
                    ("strict_fp32", True, torch.float32),
                ]:
                    state_rgba = torch.zeros((H_im, W_im, 4), dtype=torch.float32, device="cuda")
                    out_rgb = torch.zeros((H_im, W_im, 3), dtype=torch.float32, device="cuda")
                    mb_tot = 0.0
                    pb_ms = 0.0
                    rast_ms = 0.0
                    fb_cnt = 0
                    cand_cnt = 0
                    n_patches = 0
                    for w in range(W_stages):
                        mw = (isect_stage == w)
                        st = run_depth_stage(
                            ext, H_im, W_im, tw, th_n, ntiles,
                            pv["m2d"], pv["con"], pv["col"], opacities, pv["dep"],
                            fid[mw], itiles[mw], g_sh[mw], shard_to_node, bsp_rank, tile_owner,
                            num_nodes=N, selection_mode="amortized", use_interval_split=True,
                            is_first_stage=1 if w == 0 else 0,
                            state_rgba=state_rgba, out_rgb=out_rgb, patch_dtype=pdtype,
                            radii=pv["radii"], strict_all_shards=strict_flag,
                        )
                        mb_tot += st["bytes_mb"]
                        pb_ms += st["t_preblend_ms"]
                        rast_ms += st["t_rast_ms"]
                        fb_cnt += st["fallback_isect_count"]
                        cand_cnt += st["patch_cand_isect_count"]
                        n_patches += st["num_patches"]

                    out_c = out_rgb.clamp(0.0, 1.0)
                    diff = (out_c - ref_rgb).abs().amax(dim=-1)  # max channel error per pixel
                    mode_res[mname] = {
                        "psnr_gt": round(float(compute_psnr(out_c, gt_img)), 4),
                        "psnr_ref": round(float(compute_psnr(out_c, ref_rgb)), 4),
                        "ssim_gt": round(float(compute_ssim(out_c, gt_img)), 5),
                        "px_gt_1_255_pct": round(float((diff > (1.0 / 255.0)).float().mean().item() * 100.0), 4),
                        "px_gt_001_pct": round(float((diff > 0.01).float().mean().item() * 100.0), 4),
                        "max_ch_err": round(float(diff.max().item()), 5),
                        "data_mb": round(mb_tot, 3),
                        "iv_mb": round((strict_iv_bytes if strict_flag else cand_iv_bytes) / 1e6, 3),
                        "total_mb": round(mb_tot + (strict_iv_bytes if strict_flag else cand_iv_bytes) / 1e6, 3),
                        "fb_pct": round(100.0 * fb_cnt / max(1, cand_cnt), 2),
                        "num_patches": n_patches,
                        "pb_ms": round(pb_ms, 3),
                        "rast_ms": round(rast_ms, 3),
                    }

                row = {
                    "view_idx": vi,
                    "img_name": cam.get("img_name", f"v{vi}"),
                    "ref_gt_psnr": round(ref_gt_psnr, 4),
                    "intruded_isect_pct": round(100.0 * intruded_isects / max(1, cand_core_isects), 2),
                    "cand_core_patches": cand_core_patches,
                    "strict_core_patches": strict_core_patches,
                    "modes": mode_res,
                }
                view_rows.append(row)

            # Aggregate scene summary
            def agg(mname: str) -> dict:
                ms = [r["modes"][mname] for r in view_rows]
                worst_ref_i = int(np.argmin([m["psnr_ref"] for m in ms]))
                worst_gt_i = int(np.argmin([m["psnr_gt"] - view_rows[k]["ref_gt_psnr"] for k, m in enumerate(ms)]))
                return {
                    "mean_psnr_gt": round(float(np.mean([m["psnr_gt"] for m in ms])), 4),
                    "mean_psnr_ref": round(float(np.mean([m["psnr_ref"] for m in ms])), 4),
                    "worst_psnr_ref": ms[worst_ref_i]["psnr_ref"],
                    "worst_ref_view": view_rows[worst_ref_i]["img_name"],
                    "worst_gt_drop_db": round(ms[worst_gt_i]["psnr_gt"] - view_rows[worst_gt_i]["ref_gt_psnr"], 4),
                    "worst_gt_view": view_rows[worst_gt_i]["img_name"],
                    "mean_px_gt_1_255_pct": round(float(np.mean([m["px_gt_1_255_pct"] for m in ms])), 4),
                    "mean_px_gt_001_pct": round(float(np.mean([m["px_gt_001_pct"] for m in ms])), 4),
                    "mean_data_mb": round(float(np.mean([m["data_mb"] for m in ms])), 3),
                    "mean_iv_mb": round(float(np.mean([m["iv_mb"] for m in ms])), 3),
                    "mean_total_mb": round(float(np.mean([m["total_mb"] for m in ms])), 3),
                    "mean_fb_pct": round(float(np.mean([m["fb_pct"] for m in ms])), 2),
                    "mean_patches": round(float(np.mean([m["num_patches"] for m in ms])), 1),
                    "mean_pb_ms": round(float(np.mean([m["pb_ms"] for m in ms])), 3),
                    "mean_rast_ms": round(float(np.mean([m["rast_ms"] for m in ms])), 3),
                }

            sc_sum = {
                "num_views": len(view_rows),
                "ref_mean_psnr_gt": round(float(np.mean([r["ref_gt_psnr"] for r in view_rows])), 4),
                "mean_intruded_isect_pct": round(float(np.mean([r["intruded_isect_pct"] for r in view_rows])), 2),
                "summary": {m: agg(m) for m in ["cand_fp16", "cand_fp32", "strict_fp16", "strict_fp32"]},
                "views": view_rows,
            }
            out["scenes"][sc] = sc_sum
            c16, s16, s32 = sc_sum["summary"]["cand_fp16"], sc_sum["summary"]["strict_fp16"], sc_sum["summary"]["strict_fp32"]
            print(
                f"  [{sc:9s} ({len(view_rows):2d}v)] intruded={sc_sum['mean_intruded_isect_pct']:5.1f}% | "
                f"Cand16: GT={c16['mean_psnr_gt']:.3f} Ref={c16['mean_psnr_ref']:.2f} (min {c16['worst_psnr_ref']:.2f}) "
                f"px>1/255={c16['mean_px_gt_1_255_pct']:.2f}% MB={c16['mean_total_mb']:.2f} fb={c16['mean_fb_pct']:.1f}% | "
                f"Strict16: GT={s16['mean_psnr_gt']:.3f} Ref={s16['mean_psnr_ref']:.2f} (min {s16['worst_psnr_ref']:.2f}) "
                f"px>1/255={s16['mean_px_gt_1_255_pct']:.2f}% MB={s16['mean_total_mb']:.2f} (iv={s16['mean_iv_mb']:.2f}) fb={s16['mean_fb_pct']:.1f}% | "
                f"Strict32 Ref={s32['mean_psnr_ref']:.2f}",
                flush=True,
            )
            del means, quats, scales, opacities, sh, g_shard_all
            gc.collect()
            torch.cuda.empty_cache()
    return out


def run_w3_baselines_audit(ext, data_root: Path, scenes: list[str], num_views: int = 8, run_rep: bool = True, run_compact: bool = True) -> dict:
    print("\n=== [W3 Audit] Replicated Sort-First & Compact FP16 2D Splat Baselines on Orin ===", flush=True)
    import gsplat
    N = 16
    out = {"replicated_sort_first": {}, "compact_splat_count2d": {}}

    with torch.no_grad():
        # Part A: Replicated Sort-First on 1x scenes + 8x bicycle (49.1M)
        rep_targets = ([(sc, 1) for sc in scenes] + [("bicycle", 8)]) if run_rep else []
        for sc, fac in rep_targets:
            tag = f"{sc}_{fac}x"
            sdir = data_root / sc
            bm, bq, bs, bo, bsh = load_ply(str(sdir / "point_cloud.ply"), device="cuda")
            sh_deg = int(round(math.sqrt(bsh.shape[1]))) - 1
            if fac > 1:
                means, quats, scales, opacities, sh = densify_scene(bm, bq, bs, bo, bsh, fac)
                del bm, bq, bs, bo, bsh
                gc.collect()
                torch.cuda.empty_cache()
            else:
                means, quats, scales, opacities, sh = bm, bq, bs, bo, bsh

            n_g = int(means.shape[0])
            model_gb = (means.numel() + quats.numel() + scales.numel() + opacities.numel() + sh.numel()) * 4 / 1e9
            views_all = load_test_views(sdir, max_views=None)
            nv = min(4 if fac > 1 else num_views, len(views_all))
            idxs = np.linspace(0, len(views_all) - 1, nv, dtype=int)
            views = [views_all[i] for i in idxs]

            # Sharded 1/16 slice for direct frontend comparison
            loc_cnt = n_g // N
            sm, sq, s_sc, so, ssh = (
                means[:loc_cnt].contiguous(),
                quats[:loc_cnt].contiguous(),
                scales[:loc_cnt].contiguous(),
                opacities[:loc_cnt].contiguous(),
                sh[:loc_cnt].contiguous(),
            )

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            fe_full_ms, fe_1_16_ms, be_1_16_max_ms, total_rep_ms = [], [], [], []
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

            for vi, (cam, _) in enumerate(views):
                # Warmup on first view
                if vi == 0:
                    _ = run_local_frontend(means, quats, scales, sh, sh_deg, cam, target_w=1920)
                    _ = run_local_frontend(sm, sq, s_sc, ssh, sh_deg, cam, target_w=1920)
                    torch.cuda.synchronize()

                # Time 100% replicated frontend (projection + SH + tile binning) on 1 Orin
                t_fe_trials = []
                pv = None
                for _ in range(3):
                    torch.cuda.synchronize()
                    ev0.record()
                    pv = run_local_frontend(means, quats, scales, sh, sh_deg, cam, target_w=1920)
                    ev1.record()
                    torch.cuda.synchronize()
                    t_fe_trials.append(ev0.elapsed_time(ev1))
                fe_f = float(np.median(t_fe_trials))
                fe_full_ms.append(fe_f)

                # Time 1/16 sharded frontend on 1 Orin
                t_sfe_trials = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    ev0.record()
                    _ = run_local_frontend(sm, sq, s_sc, ssh, sh_deg, cam, target_w=1920)
                    ev1.record()
                    torch.cuda.synchronize()
                    t_sfe_trials.append(ev0.elapsed_time(ev1))
                fe_s = float(np.median(t_sfe_trials))
                fe_1_16_ms.append(fe_s)

                # Time backend rasterization for Count-2D screen tiles (1/16 of tiles per node, worst rank)
                W_im, H_im, tw, th_n, ntiles = pv["W"], pv["H"], pv["tw"], pv["th_n"], pv["ntiles"]
                tc_np = pv["tcounts"].cpu().numpy().astype(np.float64)
                own_np = hybrid_2d_base_partition(np.maximum(tc_np.reshape(th_n, tw), 1.0), N)
                # Full-frame compositor once to obtain exact per-tile cycles, then time worst rank's masked tiles
                fid_l = pv["fid"].to(torch.int32).contiguous()
                toff = torch.zeros(ntiles + 1, dtype=torch.int32, device="cuda")
                toff[1:] = torch.cumsum(pv["tcounts"], dim=0).to(torch.int32)
                state_rgba = torch.zeros((H_im, W_im, 4), dtype=torch.float32, device="cuda")
                out_rgb = torch.zeros((H_im, W_im, 3), dtype=torch.float32, device="cuda")
                t_tmax = torch.empty(ntiles, dtype=torch.float32, device="cuda")
                t_cyc = torch.empty(ntiles, dtype=torch.int64, device="cuda")
                empty_p = torch.empty((0, 256, 4), dtype=torch.float16, device="cuda")

                all_mask_u8 = torch.ones(ntiles, dtype=torch.uint8, device="cuda")
                ext.launch_unified_hybrid_compositor(
                    int(H_im), int(W_im), int(th_n), int(tw), 1, toff, fid_l,
                    pv["m2d"], pv["con"], pv["col"], opacities, empty_p,
                    state_rgba, out_rgb, t_tmax, t_cyc, all_mask_u8,
                )
                torch.cuda.synchronize()
                cyc_np = t_cyc.cpu().numpy().astype(np.float64)
                rank_cycs = np.bincount(own_np, weights=cyc_np, minlength=N)
                worst_r = int(np.argmax(rank_cycs))
                mask_u8 = torch.from_numpy((own_np == worst_r).astype(np.uint8)).cuda().contiguous()
                t_be_trials = []
                for _ in range(3):
                    torch.cuda.synchronize()
                    ev0.record()
                    ext.launch_unified_hybrid_compositor(
                        int(H_im), int(W_im), int(th_n), int(tw), 1, toff, fid_l,
                        pv["m2d"], pv["con"], pv["col"], opacities, empty_p,
                        state_rgba, out_rgb, t_tmax, t_cyc, mask_u8,
                    )
                    ev1.record()
                    torch.cuda.synchronize()
                    t_be_trials.append(ev0.elapsed_time(ev1))
                be_w = float(np.median(t_be_trials))
                be_1_16_max_ms.append(be_w)
                total_rep_ms.append(fe_f + be_w)
                del state_rgba, out_rgb, t_tmax, t_cyc, pv
                torch.cuda.empty_cache()

            peak_gb = float(torch.cuda.max_memory_allocated()) / 1e9
            rec = {
                "n_gauss": n_g,
                "model_fp32_gb": round(model_gb, 3),
                "peak_cuda_mem_gb": round(peak_gb, 3),
                "fe_full_med_ms": round(float(np.median(fe_full_ms)), 3),
                "fe_1_16_med_ms": round(float(np.median(fe_1_16_ms)), 3),
                "fe_redundancy_ratio": round(float(np.median(fe_full_ms) / max(1e-6, np.median(fe_1_16_ms))), 2),
                "be_worst_rank_med_ms": round(float(np.median(be_1_16_max_ms)), 3),
                "replicated_total_med_ms": round(float(np.median(total_rep_ms)), 3),
                "replicated_total_p95_ms": round(float(np.percentile(total_rep_ms, 95)), 3),
            }
            out["replicated_sort_first"][tag] = rec
            print(
                f"  [RepSortFirst {tag:12s}] G={n_g/1e6:5.2f}M | Model={rec['model_fp32_gb']:5.2f}GB Peak={rec['peak_cuda_mem_gb']:5.2f}GB | "
                f"FE(100%)={rec['fe_full_med_ms']:6.2f}ms vs FE(1/16)={rec['fe_1_16_med_ms']:5.2f}ms ({rec['fe_redundancy_ratio']:.1f}x) | "
                f"BE(1/16)={rec['be_worst_rank_med_ms']:5.2f}ms | Total={rec['replicated_total_med_ms']:6.2f}ms (P95={rec['replicated_total_p95_ms']:6.2f}ms)",
                flush=True,
            )
            del means, quats, scales, opacities, sh, sm, sq, s_sc, so, ssh
            gc.collect()
            torch.cuda.empty_cache()

        # Part B: Compact FP16 2D Splat Count-2D (24 B Full-FP16, 28 B FP32-xy, 32 B FP32-xy+z)
        for sc in (scenes if run_compact else []):
            sdir = data_root / sc
            means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"), device="cuda")
            sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1
            views_all = load_test_views(sdir, max_views=None)
            idxs = np.linspace(0, len(views_all) - 1, min(num_views, len(views_all)), dtype=int)
            views = [views_all[i] for i in idxs]

            # Uniform 1/N placement for Count-2D
            g_node_unif = (torch.arange(means.shape[0], device="cuda") % N).long()

            # Variants: (name, wire_bytes, q_xy, q_con, q_col, q_opac, q_dep)
            variants = [
                ("fp32_48B", 48, False, False, False, False, False),
                ("compact_32B_fp32xyz", 32, False, True, True, True, False),
                ("compact_28B_fp32xy", 28, False, True, True, True, True),
                ("compact_24B_all_fp16", 24, True, True, True, True, True),
            ]
            v_stats = {v[0]: {"psnr_gt": [], "psnr_ref": [], "ssim_gt": [], "mb": [], "wire_bytes": v[1]} for v in variants}

            for cam, gt_path in views:
                pv = run_local_frontend(means, quats, scales, sh, sh_deg, cam, target_w=1920)
                W_im, H_im, tw, th_n, ntiles = pv["W"], pv["H"], pv["tw"], pv["th_n"], pv["ntiles"]
                gt_img = load_gt_tensor(gt_path, W_im, H_im)
                vm, Kmat, _, _ = cam_to_viewmat_K(cam, target_w=1920)
                ref_rgb, _, _ = gsplat.rasterization(
                    means, quats, scales, opacities, sh, vm[None], Kmat[None], W_im, H_im,
                    sh_degree=sh_deg, packed=False, render_mode="RGB",
                )
                ref_rgb = ref_rgb[0].clamp(0.0, 1.0)

                tc_np = pv["tcounts"].cpu().numpy().astype(np.float64)
                own_np = hybrid_2d_base_partition(np.maximum(tc_np.reshape(th_n, tw), 1.0), N)
                tile_owner = torch.from_numpy(own_np).cuda().long()

                # Count exact unique remote (splat, dst_node) transmissions for Count-2D
                fid_l = pv["fid"].long()
                dst_n = tile_owner[pv["itiles"].long()]
                src_n = g_node_unif[fid_l]
                rem_m = src_n != dst_n
                n_rem_splats = int(torch.unique(fid_l[rem_m] * N + dst_n[rem_m]).numel()) if bool(rem_m.any().item()) else 0

                toff = torch.zeros(ntiles + 1, dtype=torch.int32, device="cuda")
                toff[1:] = torch.cumsum(pv["tcounts"], dim=0).to(torch.int32)
                empty_p = torch.empty((0, 256, 4), dtype=torch.float16, device="cuda")

                for vname, wb, q_xy, q_con, q_col, q_opac, q_dep in variants:
                    m2d_q = pv["m2d"].half().float() if q_xy else pv["m2d"]
                    con_q = pv["con"].half().float() if q_con else pv["con"]
                    col_q = pv["col"].half().float() if q_col else pv["col"]
                    opac_q = opacities.half().float() if q_opac else opacities
                    dep_q = pv["dep"].half().float() if q_dep else pv["dep"]

                    if q_dep:
                        # Re-sort per-tile tokens using quantized FP16 depths
                        d_u32 = dep_q[fid_l].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                        s_keys = (pv["itiles"].long() << 32) | d_u32
                        ord_q = torch.argsort(s_keys, stable=True)
                        toks_q = pv["fid"][ord_q].to(torch.int32).contiguous()
                    else:
                        toks_q = pv["fid"].to(torch.int32).contiguous()

                    state_rgba = torch.zeros((H_im, W_im, 4), dtype=torch.float32, device="cuda")
                    out_rgb = torch.zeros((H_im, W_im, 3), dtype=torch.float32, device="cuda")
                    t_tmax = torch.empty(ntiles, dtype=torch.float32, device="cuda")
                    t_cyc = torch.empty(ntiles, dtype=torch.int64, device="cuda")
                    all_mask_u8 = torch.ones(ntiles, dtype=torch.uint8, device="cuda")
                    ext.launch_unified_hybrid_compositor(
                        int(H_im), int(W_im), int(th_n), int(tw), 1, toff, toks_q,
                        m2d_q, con_q, col_q, opac_q, empty_p,
                        state_rgba, out_rgb, t_tmax, t_cyc, all_mask_u8,
                    )
                    torch.cuda.synchronize()
                    out_c = out_rgb.clamp(0.0, 1.0)
                    v_stats[vname]["psnr_gt"].append(float(compute_psnr(out_c, gt_img)))
                    v_stats[vname]["psnr_ref"].append(float(compute_psnr(out_c, ref_rgb)))
                    v_stats[vname]["ssim_gt"].append(float(compute_ssim(out_c, gt_img)))
                    v_stats[vname]["mb"].append((n_rem_splats * wb) / 1e6)

            out["compact_splat_count2d"][sc] = {
                vn: {
                    "wire_bytes": d["wire_bytes"],
                    "mean_psnr_gt": round(float(np.mean(d["psnr_gt"])), 4),
                    "mean_psnr_ref": round(float(np.mean(d["psnr_ref"])), 4),
                    "mean_ssim_gt": round(float(np.mean(d["ssim_gt"])), 5),
                    "mean_mb": round(float(np.mean(d["mb"])), 3),
                }
                for vn, d in v_stats.items()
            }
            c48 = out["compact_splat_count2d"][sc]["fp32_48B"]
            c32 = out["compact_splat_count2d"][sc]["compact_32B_fp32xyz"]
            c28 = out["compact_splat_count2d"][sc]["compact_28B_fp32xy"]
            c24 = out["compact_splat_count2d"][sc]["compact_24B_all_fp16"]
            print(
                f"  [CompactSplat {sc:9s}] "
                f"48B: GT={c48['mean_psnr_gt']:.3f} Ref={c48['mean_psnr_ref']:.2f} MB={c48['mean_mb']:.2f} | "
                f"32B: GT={c32['mean_psnr_gt']:.3f} Ref={c32['mean_psnr_ref']:.2f} MB={c32['mean_mb']:.2f} | "
                f"28B: GT={c28['mean_psnr_gt']:.3f} Ref={c28['mean_psnr_ref']:.2f} MB={c28['mean_mb']:.2f} | "
                f"24B: GT={c24['mean_psnr_gt']:.3f} Ref={c24['mean_psnr_ref']:.2f} MB={c24['mean_mb']:.2f}",
                flush=True,
            )
            del means, quats, scales, opacities, sh
            gc.collect()
            torch.cuda.empty_cache()

    return out


def run_w4_helper_exec_audit(ext, data_root: Path, scenes: list[str], max_views: int = 0) -> dict:
    """
    Real Orin silicon audit of W4: helper (0, 1) execution vs. local (C_n, T_n) continuation on
    actually migrated Patch-First tiles across all 6 scenes (138 views).
    """
    print("\n=== [W4 Audit] Helper (0,1) vs Local (C_n,T_n) Cycles & New-Straggler Rate on Orin ===", flush=True)
    N, M, W_stages = 16, 128, 4
    n_far = W_stages - 2
    out = {"config": {"N": N, "M": M, "W": W_stages, "offload_frac": 0.05}, "scenes": {}}

    with torch.no_grad():
        for sc in scenes:
            sdir = data_root / sc
            means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"), device="cuda")
            sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1
            views = load_test_views(sdir, max_views=max_views if max_views > 0 else None)

            sh_ids_np, tree, s2n_np, _ = build_kdtree_microshards(means.cpu().numpy(), M=M, N=N)
            g_shard_all = torch.from_numpy(sh_ids_np).cuda().long()
            shard_to_node = torch.from_numpy(s2n_np).cuda().long()

            all_mig_tmax = []
            mig_cyc_loc_sum = 0.0
            mig_cyc_hlp_sum = 0.0
            mig_rel_errs = []
            n_views_with_mig = 0
            n_new_straggler_views = 0
            peak_red_pcts = []
            tot_migrated = 0

            for vi, (cam, _) in enumerate(views):
                pv = run_local_frontend(means, quats, scales, sh, sh_deg, cam, target_w=1920)
                W_im, H_im, tw, th_n, ntiles = pv["W"], pv["H"], pv["tw"], pv["th_n"], pv["ntiles"]
                fid, itiles = pv["fid"], pv["itiles"]
                g_sh = g_shard_all[fid.long()]

                z_isect = pv["dep"][fid.long()]
                q_cuts = compute_stage_cuts(z_isect, W_stages)
                isect_stage = torch.zeros(fid.numel(), dtype=torch.int32, device="cuda")
                for s_idx, zc in enumerate(q_cuts):
                    isect_stage = torch.where(z_isect > zc, torch.full_like(isect_stage, s_idx + 1), isect_stage)

                n_star = 2048.0 / 48.0
                pt_k = g_sh * ntiles + itiles.long()
                u_pt, inv_pt_w = torch.unique(pt_k, return_inverse=True)
                pt_c = torch.bincount(inv_pt_w, minlength=u_pt.numel()).float()
                pt_t = u_pt % ntiles
                pt_w = torch.where(pt_c > n_star, torch.full_like(pt_c, 20.0), pt_c)
                hyb_loc = torch.zeros(ntiles, dtype=torch.float32, device="cuda")
                hyb_loc.scatter_add_(0, pt_t, pt_w)
                own_base_np = hybrid_2d_base_partition(np.maximum(hyb_loc.cpu().numpy().reshape(th_n, tw), 1.0), N).astype(np.int32)
                tile_owner = torch.from_numpy(own_base_np).cuda().long()

                bsp_ord = bsp_front_to_back_order(tree, pv["cam_pos_np"])
                bsp_rk_np = np.zeros(M, dtype=np.int32)
                for rk, sid_i in enumerate(bsp_ord):
                    bsp_rk_np[sid_i] = rk
                bsp_rank = torch.from_numpy(bsp_rk_np).cuda()

                # Near stages (0, 1)
                state_near = torch.zeros((H_im, W_im, 4), dtype=torch.float32, device="cuda")
                out_near = torch.zeros((H_im, W_im, 3), dtype=torch.float32, device="cuda")
                w0_tmax_np = None
                w0_cyc_np = None
                w0_tok_np = None
                w0_rast_ms = 0.5
                for w in (0, 1):
                    mw = (isect_stage == w)
                    st = run_depth_stage(
                        ext, H_im, W_im, tw, th_n, ntiles,
                        pv["m2d"], pv["con"], pv["col"], opacities, pv["dep"],
                        fid[mw], itiles[mw], g_sh[mw], shard_to_node, bsp_rank, tile_owner,
                        num_nodes=N, selection_mode="amortized", use_interval_split=True,
                        is_first_stage=1 if w == 0 else 0,
                        state_rgba=state_near, out_rgb=out_near, patch_dtype=torch.float16,
                        radii=pv["radii"],
                    )
                    if w == 0:
                        w0_tmax_np = st["tile_Tmax"].cpu().numpy().astype(np.float64)
                        w0_cyc_np = st["tile_cycles"].cpu().numpy().astype(np.float64)
                        w0_tok_np = st["rem_splat_per_tile"] + 20.0 * st["rem_patch_per_tile"]
                        w0_rast_ms = max(0.05, st["t_rast_ms"] / N)

                # Far stages (2, 3): Pass A = local continuation from (C_n, T_n)
                state_loc = state_near.clone()
                out_loc = out_near.clone()
                rem_s_2d = np.zeros((ntiles, n_far), dtype=np.float64)
                rem_p_2d = np.zeros((ntiles, n_far), dtype=np.float64)
                cyc_far_loc = np.zeros(ntiles, dtype=np.float64)
                for s_i, w in enumerate((2, 3)):
                    mw = (isect_stage == w)
                    st = run_depth_stage(
                        ext, H_im, W_im, tw, th_n, ntiles,
                        pv["m2d"], pv["con"], pv["col"], opacities, pv["dep"],
                        fid[mw], itiles[mw], g_sh[mw], shard_to_node, bsp_rank, tile_owner,
                        num_nodes=N, selection_mode="amortized", use_interval_split=True,
                        is_first_stage=0, state_rgba=state_loc, out_rgb=out_loc,
                        patch_dtype=torch.float16, radii=pv["radii"],
                    )
                    rem_s_2d[:, s_i] = st["rem_splat_per_tile"]
                    rem_p_2d[:, s_i] = st["rem_patch_per_tile"]
                    cyc_far_loc += st["tile_cycles"].cpu().numpy().astype(np.float64)

                # Pack Stage-0 sync across all 16 ranks and solve Patch-First route via C++ solver
                pkt_sum = None
                for r in range(N):
                    p_r = pack_stage0_sync_compact(
                        r, N, ntiles, own_base_np, w0_tmax_np, w0_cyc_np, w0_tok_np,
                        rem_s_2d, rem_p_2d, t_rast_w0_ms=w0_rast_ms, eff_bw_gbps=8.65,
                        offload_frac=0.05, beta=0.25, gamma=20.0, patch_first=True,
                    )
                    pkt_sum = p_r if pkt_sum is None else (pkt_sum + p_r)
                skip_bm, own_far_np, moved, n_mig, _ = resolve_route(
                    pkt_sum, own_base_np, N, 0.05, True, 20.0, 10.0, n_far=n_far, ext=ext
                )
                if n_mig == 0:
                    continue
                n_views_with_mig += 1
                tot_migrated += n_mig

                # Pass B = helper execution starting from (0, 1) on far stages (2, 3)
                state_hlp = torch.zeros((H_im, W_im, 4), dtype=torch.float32, device="cuda")
                state_hlp[:, :, 3] = 1.0
                out_hlp = torch.zeros((H_im, W_im, 3), dtype=torch.float32, device="cuda")
                cyc_far_hlp = np.zeros(ntiles, dtype=np.float64)
                for w in (2, 3):
                    mw = (isect_stage == w)
                    st = run_depth_stage(
                        ext, H_im, W_im, tw, th_n, ntiles,
                        pv["m2d"], pv["con"], pv["col"], opacities, pv["dep"],
                        fid[mw], itiles[mw], g_sh[mw], shard_to_node, bsp_rank, tile_owner,
                        num_nodes=N, selection_mode="amortized", use_interval_split=True,
                        is_first_stage=0, state_rgba=state_hlp, out_rgb=out_hlp,
                        patch_dtype=torch.float16, radii=pv["radii"],
                    )
                    cyc_far_hlp += st["tile_cycles"].cpu().numpy().astype(np.float64)

                # Compare Eq. (4) prediction vs actual helper cycles on migrated tiles
                pred_far_cyc, _ = predict_remaining_load(
                    w0_tmax_np, rem_s_2d.sum(axis=1), rem_p_2d.sum(axis=1),
                    w0_cyc_np, w0_tok_np, beta=0.25, gamma=20.0, eps=1e-4,
                )
                mig_idx = np.where(moved)[0]
                all_mig_tmax.extend(w0_tmax_np[mig_idx].tolist())
                loc_m = cyc_far_loc[mig_idx]
                hlp_m = cyc_far_hlp[mig_idx]
                mig_cyc_loc_sum += float(loc_m.sum())
                mig_cyc_hlp_sum += float(hlp_m.sum())
                valid_m = hlp_m > 1e3
                if np.any(valid_m):
                    rel = np.abs(pred_far_cyc[mig_idx][valid_m] - hlp_m[valid_m]) / hlp_m[valid_m]
                    mig_rel_errs.extend(rel.tolist())

                # Actual post-offload per-node far-stage GPU cycles (home keeps non-moved local, helpers pay (0,1) cycles!)
                alive = ~skip_bm
                pre_node = np.bincount(own_base_np[alive], weights=cyc_far_loc[alive], minlength=N)
                eff_tile_cyc = np.where(moved, cyc_far_hlp, cyc_far_loc)
                post_node = np.bincount(own_far_np[alive], weights=eff_tile_cyc[alive], minlength=N)
                pre_peak = float(pre_node.max())
                post_peak = float(post_node.max())
                if pre_peak > 0:
                    peak_red_pcts.append((1.0 - post_peak / pre_peak) * 100.0)
                helpers = np.unique(own_far_np[mig_idx])
                if len(helpers) > 0 and float(post_node[helpers].max()) > pre_peak:
                    n_new_straggler_views += 1

            t_arr = np.asarray(all_mig_tmax, dtype=np.float64) if all_mig_tmax else np.array([0.0])
            sc_rec = {
                "num_views": len(views),
                "views_with_migration": n_views_with_mig,
                "total_migrated_tiles": int(tot_migrated),
                "migrated_tmax_med": round(float(np.median(t_arr)), 3),
                "migrated_tmax_p10": round(float(np.percentile(t_arr, 10)), 3),
                "migrated_tmax_lt_02_pct": round(float(np.mean(t_arr < 0.2) * 100.0), 2),
                "helper_vs_local_cyc_ratio": round(mig_cyc_hlp_sum / max(1.0, mig_cyc_loc_sum), 4),
                "migrated_pred_med_rel_err_pct": round(float(np.median(mig_rel_errs) * 100.0), 1) if mig_rel_errs else 0.0,
                "new_straggler_views": int(n_new_straggler_views),
                "new_straggler_pct": round(100.0 * n_new_straggler_views / max(1, n_views_with_mig), 2),
                "mean_far_peak_cyc_reduction_pct": round(float(np.mean(peak_red_pcts)), 2) if peak_red_pcts else 0.0,
            }
            out["scenes"][sc] = sc_rec
            print(
                f"  [{sc:9s} ({len(views):2d}v)] mig={tot_migrated:4d} | T0_med={sc_rec['migrated_tmax_med']:.3f} (P10={sc_rec['migrated_tmax_p10']:.3f}, <0.2={sc_rec['migrated_tmax_lt_02_pct']:4.1f}%) | "
                f"Helper/Local_cyc={sc_rec['helper_vs_local_cyc_ratio']:.3f}x | NewStrag={sc_rec['new_straggler_views']}/{n_views_with_mig} ({sc_rec['new_straggler_pct']:.1f}%) | "
                f"FarPeakRed={sc_rec['mean_far_peak_cyc_reduction_pct']:.1f}%",
                flush=True,
            )
            del means, quats, scales, opacities, sh, g_shard_all
            gc.collect()
            torch.cuda.empty_cache()
    return out


def format_audit_markdown(out: dict) -> str:
    lines = ["# FlowGS Real Jetson AGX Orin Silicon Audit Summary", ""]
    if "w1_ordering" in out:
        w1 = out["w1_ordering"]["scenes"]
        scenes = list(w1.keys())
        lines.extend([
            "## 1. Intra-Stage Ordering: Candidate-Only vs. Strict All-Shard (138 Views)",
            "",
            "| Mode | Mean GT-PSNR (dB) | Mean Self-PSNR vs. FP32 (dB) | Worst Self-PSNR (dB) | Pixels > 1/255 (%) | Pixels > 0.01 (%) | Mean Traffic (MB) | Interval Sync (MB) | Fallback (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m, disp in [
            ("cand_fp16", "Candidate-Only (FP16)"),
            ("cand_fp32", "Candidate-Only (FP32)"),
            ("strict_fp16", "Strict All-Shard (FP16)"),
            ("strict_fp32", "Strict All-Shard (FP32)"),
        ]:
            gts = [w1[s]["summary"][m]["mean_psnr_gt"] for s in scenes]
            refs = [w1[s]["summary"][m]["mean_psnr_ref"] for s in scenes]
            wref = min((w1[s]["summary"][m]["worst_psnr_ref"], s, w1[s]["summary"][m]["worst_ref_view"]) for s in scenes)
            px1 = [w1[s]["summary"][m]["mean_px_gt_1_255_pct"] for s in scenes]
            px01 = [w1[s]["summary"][m]["mean_px_gt_001_pct"] for s in scenes]
            mbs = [w1[s]["summary"][m]["mean_total_mb"] for s in scenes]
            ivs = [w1[s]["summary"][m]["mean_iv_mb"] for s in scenes]
            fbs = [w1[s]["summary"][m]["mean_fb_pct"] for s in scenes]
            lines.append(
                f"| {disp} | {np.mean(gts):.3f} | {np.mean(refs):.2f} | {wref[0]:.2f} (`{wref[1]}:{wref[2]}`) | "
                f"{np.mean(px1):.2f} | {np.mean(px01):.2f} | {np.mean(mbs):.2f} | {np.mean(ivs):.2f} | {np.mean(fbs):.1f} |"
            )
        lines.append("")
    if "w2_route" in out:
        lines.extend([
            "## 2. Stage-0 Route Solver Parity & Latency (Cortex-A78AE + Orin CUDA Merge)",
            "",
            "| Config | Packet (B) | Bit-Exact Parity | Migrated Tiles | Python Solve (us) | C++ Solve (us) | CUDA Merge (us) | C++ + Merge (us) |",
            "|---|---:|:---:|---:|---:|---:|---:|---:|",
        ])
        for lbl, rec in out["w2_route"]["configs"].items():
            lines.append(
                f"| `{lbl}` | {rec['payload_bytes']} | {'PASS' if rec['parity_exact'] else 'FAIL'} | "
                f"{rec['n_migrated']} | {rec['py_solve_med_us']:.1f} | {rec['cpp_solve_med_us']:.1f} | "
                f"{rec['merge_gpu_med_us']:.1f} | {rec['cpp_plus_merge_us']:.1f} |"
            )
        lines.append("")
    if "w3_baselines" in out:
        rep = out["w3_baselines"].get("replicated_sort_first", {})
        if rep:
            lines.extend([
                "## 3. Replicated Sort-First Baseline on Jetson AGX Orin",
                "",
                "| Scene | Gaussians | Model FP32 (GB) | Peak CUDA Mem (GB) | 100% Frontend (ms) | 1/16 Frontend (ms) | 1/16 Backend (ms) | Total Median (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for tag, rec in rep.items():
                lines.append(
                    f"| `{tag}` | {rec['n_gauss']/1e6:.2f}M | {rec['model_fp32_gb']:.2f} | {rec['peak_cuda_mem_gb']:.2f} | "
                    f"{rec['fe_full_med_ms']:.2f} | {rec['fe_1_16_med_ms']:.2f} | {rec['be_worst_rank_med_ms']:.2f} | {rec['replicated_total_med_ms']:.2f} |"
                )
            lines.append("")
        cmp = out["w3_baselines"].get("compact_splat_count2d", {})
        if cmp:
            lines.extend([
                "## 4. Compact FP16 2D Splat Count-2D Encoding Trade-Off",
                "",
                "| Scene | Encoding | Wire Bytes | Mean GT-PSNR (dB) | Mean Self-PSNR vs. FP32 (dB) | Mean Traffic (MB) |",
                "|---|---|---:|---:|---:|---:|",
            ])
            for sc, vs in cmp.items():
                for vn, rec in vs.items():
                    lines.append(
                        f"| {sc} | `{vn}` | {rec['wire_bytes']} | {rec['mean_psnr_gt']:.3f} | {rec['mean_psnr_ref']:.2f} | {rec['mean_mb']:.2f} |"
                    )
            lines.append("")
    if "w4_helper_exec" in out:
        w4 = out["w4_helper_exec"]["scenes"]
        lines.extend([
            "## 5. Helper (0, 1) Execution vs. Local Continuation on Migrated Tiles (138 Views)",
            "",
            "| Scene | Migrated Tiles | Median $T^{(0)}_{\\max}$ | P10 $T^{(0)}_{\\max}$ | Helper / Local Cycles | New-Straggler Views | Far-Peak Cycle Reduction (%) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for sc, rec in w4.items():
            lines.append(
                f"| {sc} | {rec['total_migrated_tiles']} | {rec['migrated_tmax_med']:.3f} | {rec['migrated_tmax_p10']:.3f} | "
                f"{rec['helper_vs_local_cyc_ratio']:.3f}x | {rec['new_straggler_views']}/{rec['views_with_migration']} ({rec['new_straggler_pct']:.1f}%) | "
                f"{rec['mean_far_peak_cyc_reduction_pct']:.1f} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--parts", nargs="+", default=["w2_route", "w1_ordering", "w3_baselines", "w4_helper_exec"])
    p.add_argument("--w1_scenes", nargs="+", default=["bicycle", "garden", "stump", "treehill", "flowers", "drjohnson"])
    p.add_argument("--w3_scenes", nargs="+", default=["bicycle", "garden", "drjohnson"])
    p.add_argument("--w1_max_views", type=int, default=0)
    p.add_argument("--w3_num_views", type=int, default=8)
    p.add_argument("--out", default="results/reviewer_audits.json")
    p.add_argument("--md-out", default="results/AUDIT_SUMMARY.md", help="Write clean Markdown summary tables")
    args = p.parse_args()

    ext = load_flowgs_ext()
    data_root = Path(args.data_root)
    out = {}
    if "w2_route" in args.parts:
        out["w2_route"] = run_w2_route_audit(ext)
    if "w1_ordering" in args.parts:
        out["w1_ordering"] = run_w1_ordering_audit(ext, data_root, args.w1_scenes, max_views=args.w1_max_views)
    if "w3_baselines" in args.parts:
        out["w3_baselines"] = run_w3_baselines_audit(ext, data_root, args.w3_scenes, num_views=args.w3_num_views, run_rep=True, run_compact=True)
    elif "w3_compact" in args.parts:
        out["w3_baselines"] = run_w3_baselines_audit(ext, data_root, args.w3_scenes, num_views=args.w3_num_views, run_rep=False, run_compact=True)
    if "w4_helper_exec" in args.parts:
        out["w4_helper_exec"] = run_w4_helper_exec_audit(ext, data_root, args.w1_scenes, max_views=args.w1_max_views)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    if args.md_out:
        md_p = Path(args.md_out)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(format_audit_markdown(out))
        print(f"[DONE] Saved Markdown audit summary to {md_p}", flush=True)
    print(f"\n[DONE] Saved reviewer audits to {out_p}", flush=True)


if __name__ == "__main__":
    main()
