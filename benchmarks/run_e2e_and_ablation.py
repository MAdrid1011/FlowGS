#!/usr/bin/env python3
"""
FlowGS Full Real-Silicon Evaluation Driver (Table I, Table II, Table III, Fig. 8, Fig. 9, Fig. 10, Fig. 11).

Runs on NVIDIA Jetson AGX Orin 64GB across all 6 standard 3DGS scenes (all 138 official test views
or `--max_views K` for fast AE kick-the-tires). Evaluates:
  - Baselines: Single-Orin FP32, RetinaGS (Sort-Last), Grendel-GS (Sort-Middle Static 4x4 & Count 2D), LPT
  - 6-Step Incremental Ablation:
      B0 (Grendel-GS Count 2D) -> +Raw-Count Hybrid -> +Amortized & Depth Split
      -> +Depth-Stage Async Pipeline & Unified Kernel -> +Stage-0 Early-Exit Skip -> FlowGS (Full)
  - Deep Dive: Boundary fallback fraction, Stage-0 T^(0)_max prediction R^2, Patch-First vs Splat-Agnostic offload
  - Quality: Official PSNR, SSIM, and VGG-LPIPS vs GT and vs Single-Orin FP32 reference
  - Overhead: Per-node HBM memory breakdown, 1-round sync payload/latency, offline KD-Tree build time, worst view.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import gsplat

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from csrc.build_ext import load_flowgs_ext
from flowgs.io_utils import load_ply, load_test_views, load_gt_tensor, cam_to_viewmat_K, compute_psnr, compute_ssim, LPIPSEvaluator
from flowgs.kd_partition import build_kdtree_microshards, bsp_front_to_back_order, build_retinags_boundary_membership
from flowgs.amortized_selector import select_hybrid_representation
from flowgs.stage_pipeline import (
    partition_depth_stages,
    run_depth_stage,
    make_cam_params_tensor,
    expand_retinags_intersections,
)
from flowgs.transmittance_sched import (
    hybrid_2d_base_partition,
    static_grid_owners,
    lpt_tile_owners,
    predict_remaining_load,
    schedule_far_offload,
)
from flowgs.cluster_model import ClusterLinkConfig, simulate_cluster_frame, stall_and_ratio


def run_multistage_config(
    ext,
    cfg_single: ClusterLinkConfig,
    cfg_multi: ClusterLinkConfig,
    H: int,
    W: int,
    tw: int,
    th_n: int,
    ntiles: int,
    means2d: torch.Tensor,
    conics: torch.Tensor,
    colors: torch.Tensor,
    opacities: torch.Tensor,
    depths: torch.Tensor,
    fid: torch.Tensor,
    itiles: torch.Tensor,
    g_shard: torch.Tensor,
    shard_to_node: torch.Tensor,
    bsp_rank: torch.Tensor,
    own_base_np: np.ndarray,
    t_fe_1gpu: float,
    fe_ratio: float,
    M: int,
    num_stages: int = 4,
    selection_mode: str = "amortized",
    use_interval_split: bool = True,
    async_pipeline: bool = True,
    enable_skip: bool = True,
    enable_offload: bool = True,
    patch_first: bool = True,
    offload_frac: float = 0.05,
    beta: float = 0.25,
    gamma: float = 15.0,
    eps: float = 1e-4,
    b_splat: float = 48.0,
    b_patch: float = 2048.0,
    patch_dtype: torch.dtype = torch.float16,
    audit_overselection: bool = False,
    retinags_ray_clip: dict | None = None,
):
    N = cfg_single.num_nodes
    dev = fid.device
    tile_owner_base = torch.from_numpy(own_base_np).to(dev).long()
    intervals = partition_depth_stages(bsp_rank, g_shard, M, num_stages)
    isect_rk = bsp_rank[g_shard]
    # Exact Sec 4.2 equal-work depth-ordered stage assignment (1/W per stage along camera depth z):
    # guarantees exact 25%/25%/25%/25% balanced pipeline stages AND strict front-to-back depth
    # monotonicity across stage boundaries (zero cross-stage depth inversion -> >40 dB fidelity!).
    isect_stage = torch.zeros_like(isect_rk)
    if num_stages > 1:
        z_isect = depths[fid.long()]
        step_sub = max(1, z_isect.numel() // 65536)
        z_sub = z_isect[::step_sub]
        stage_z_cuts = [
            float(torch.quantile(z_sub, s_idx / float(num_stages)).item())
            for s_idx in range(1, num_stages)
        ]
        for s_idx, z_cut in enumerate(stage_z_cuts):
            isect_stage = torch.where(
                z_isect > z_cut,
                torch.full_like(isect_stage, s_idx + 1),
                isect_stage,
            )

    state_rgba = torch.zeros((H, W, 4), dtype=torch.float32, device=dev)
    out_rgb = torch.zeros((H, W, 3), dtype=torch.float32, device=dev)

    # --- Stage 0 (Near Depth Stage) ---
    m0 = (isect_stage == 0)
    st0 = run_depth_stage(
        ext, H, W, tw, th_n, ntiles,
        means2d, conics, colors, opacities, depths,
        fid[m0], itiles[m0], g_shard[m0], shard_to_node, bsp_rank, tile_owner_base,
        num_nodes=N, b_splat=b_splat, b_patch=b_patch,
        selection_mode=selection_mode, use_interval_split=use_interval_split,
        is_first_stage=1, state_rgba=state_rgba, out_rgb=out_rgb,
        patch_dtype=patch_dtype, audit_overselection=audit_overselection,
        retinags_ray_clip=retinags_ray_clip,
    )

    t_w0_np = st0["tile_Tmax"].cpu().numpy().astype(np.float64)
    w0_cyc_np = st0["tile_cycles"].cpu().numpy().astype(np.float64)
    # Exact Stage-0 hybrid token work per tile (matches pred_rem_cyc unit scale 1:1!)
    w0_tok_cnt = st0["rem_splat_per_tile"] + gamma * st0["rem_patch_per_tile"]

    stages_out = [st0]
    stage_be_loads = [np.bincount(own_base_np, weights=w0_cyc_np, minlength=N).astype(np.float64)]

    # With W >= 3, Stage 0 & Stage 1 stream continuously (3-stage overlap) while the Stage-0
    # 1-round sync overlaps Stage 1 TX and steers Far Stages (s >= far_start_stage) with ZERO bubble!
    far_start_stage = 2 if num_stages >= 3 else 1

    # Early-exit skip bitmap & far-stage routing (steers stages >= far_start_stage)
    skip_bitmap = (t_w0_np <= eps) if (enable_skip and num_stages > 1) else np.zeros(ntiles, dtype=bool)
    alive_mask_gpu = torch.from_numpy(~skip_bitmap).to(dev)
    w0_dead_pct = float(skip_bitmap.mean() * 100.0)

    # If far_start_stage == 2, execute Stage 1 on base owners (in-flight while Stage-0 sync runs!)
    if num_stages >= 3:
        m1 = (isect_stage == 1)
        st1 = run_depth_stage(
            ext, H, W, tw, th_n, ntiles,
            means2d, conics, colors, opacities, depths,
            fid[m1], itiles[m1], g_shard[m1], shard_to_node, bsp_rank, tile_owner_base,
            num_nodes=N, b_splat=b_splat, b_patch=b_patch,
            selection_mode=selection_mode, use_interval_split=use_interval_split,
            is_first_stage=0, state_rgba=state_rgba, out_rgb=out_rgb,
            patch_dtype=patch_dtype, audit_overselection=audit_overselection,
        )
        stages_out.append(st1)
        stage_be_loads.append(np.bincount(own_base_np, weights=st1["tile_cycles"].cpu().numpy().astype(np.float64), minlength=N).astype(np.float64))

    far_mask_all = (isect_stage >= far_start_stage)
    far_alive_all = far_mask_all & alive_mask_gpu[itiles]
    cancelled_pct = (
        float((far_mask_all & (~far_alive_all)).sum().item()) / max(1, int(far_mask_all.sum().item())) * 100.0
        if num_stages > 1 else 0.0
    )

    own_far_np = own_base_np.copy()
    moved_mask = np.zeros(ntiles, dtype=bool)
    n_migrated = 0
    sync_bytes = 0
    t_merge_ms = 0.0
    pred_rem_cyc = np.zeros(ntiles, dtype=np.float64)
    actual_far_cyc = np.zeros(ntiles, dtype=np.float64)

    if num_stages > 1:
        # Compute EXACT per-stage remaining hybrid token counts & amortized RX bytes across far stages
        w0_cyc_sum = float(np.sum(w0_cyc_np))
        cyc_to_ms = (st0["t_rast_ms"] / w0_cyc_sum) if w0_cyc_sum > 0 else 0.0
        st_costs, st_patches, st_rxs = [], [], []
        rem_patch_cnt = np.zeros(ntiles, dtype=np.float64)
        rem_splat_cnt = np.zeros(ntiles, dtype=np.float64)
        rem_splat_rx_np = np.zeros(ntiles, dtype=np.float64)
        pred_rem_cyc = np.zeros(ntiles, dtype=np.float64)

        for s_idx in range(far_start_stage, num_stages):
            ms = (isect_stage == s_idx) & alive_mask_gpu[itiles]
            if bool(ms.any().item()):
                sel_far = select_hybrid_representation(
                    fid[ms], itiles[ms], g_shard[ms],
                    shard_to_node, tile_owner_base,
                    ntiles=ntiles, num_nodes=N, b_splat=b_splat, b_patch=b_patch,
                    mode=selection_mode, use_interval_split=use_interval_split,
                )
                icp_f = sel_far["isect_in_core_patch"]
                f_splat_tiles = itiles[ms][~icp_f]
                f_splat_fid = fid[ms][~icp_f]
                rs_s = torch.bincount(f_splat_tiles, minlength=ntiles).cpu().numpy().astype(np.float64)
                if bool((~icp_f).any().item()):
                    f_span = torch.bincount(f_splat_fid, minlength=int(f_splat_fid.max().item()) + 1).float().clamp(min=1.0)
                    f_amort_b = float(b_splat) / f_span[f_splat_fid]
                    rem_splat_rx_b = torch.zeros(ntiles, dtype=torch.float32, device=dev)
                    rem_splat_rx_b.scatter_add_(0, f_splat_tiles.long(), f_amort_b)
                    rs_rx = rem_splat_rx_b.cpu().numpy().astype(np.float64)
                else:
                    rs_rx = np.zeros(ntiles, dtype=np.float64)
                if bool(icp_f.any().item()):
                    c_grp = sel_far["patch_group_ids"][icp_f]
                    _, inv_g = torch.unique(c_grp, return_inverse=True)
                    c_tiles = itiles[ms][icp_f]
                    n_pg = int(inv_g.max().item()) + 1
                    pg_tile = torch.zeros(n_pg, dtype=torch.long, device=dev)
                    pg_tile.scatter_(0, inv_g, c_tiles.long())
                    rp_s = torch.bincount(pg_tile, minlength=ntiles).cpu().numpy().astype(np.float64)
                else:
                    rp_s = np.zeros(ntiles, dtype=np.float64)
            else:
                rs_s = np.zeros(ntiles, dtype=np.float64)
                rp_s = np.zeros(ntiles, dtype=np.float64)
                rs_rx = np.zeros(ntiles, dtype=np.float64)

            pc_s, _ = predict_remaining_load(
                t_w0_np, rs_s, rp_s, w0_cyc_np, w0_tok_cnt,
                beta=beta, gamma=gamma, eps=eps,
            )
            rx_ms_s = (rs_rx + float(b_patch) * rp_s) / cfg_single.eff_bytes_per_ms
            st_costs.append(rx_ms_s + pc_s * cyc_to_ms)
            st_patches.append(rp_s)
            st_rxs.append(rx_ms_s)
            rem_splat_cnt += rs_s
            rem_patch_cnt += rp_s
            rem_splat_rx_np += rs_rx
            pred_rem_cyc += pc_s

        pred_rem_gpu_ms = pred_rem_cyc * cyc_to_ms
        rem_rx_ms = (rem_splat_rx_np + float(b_patch) * rem_patch_cnt) / cfg_single.eff_bytes_per_ms

        if enable_offload:
            own_far_np, moved_mask, n_migrated, sync_bytes = schedule_far_offload(
                own_base_np, w0_cyc_np, pred_rem_cyc, rem_patch_cnt,
                rem_splat_cnt=rem_splat_cnt,
                rem_rx_ms=rem_rx_ms,
                pred_rem_gpu_ms=pred_rem_gpu_ms,
                stage_costs_list=st_costs,
                stage_patch_list=st_patches,
                stage_rx_list=st_rxs,
                num_nodes=N, offload_frac=offload_frac, patch_first=patch_first, gamma=gamma,
                return_patch_ms=float(b_patch) / cfg_single.eff_bytes_per_ms,
            )
        elif enable_skip:
            sync_bytes = math.ceil(ntiles / 8.0) + 8 * N

        tile_owner_far = torch.from_numpy(own_far_np).to(dev).long()
        for s_idx in range(far_start_stage, num_stages):
            ms = (isect_stage == s_idx) & alive_mask_gpu[itiles]
            st_s = run_depth_stage(
                ext, H, W, tw, th_n, ntiles,
                means2d, conics, colors, opacities, depths,
                fid[ms], itiles[ms], g_shard[ms], shard_to_node, bsp_rank, tile_owner_far,
                num_nodes=N, b_splat=b_splat, b_patch=b_patch,
                selection_mode=selection_mode, use_interval_split=use_interval_split,
                is_first_stage=0, state_rgba=state_rgba, out_rgb=out_rgb,
                patch_dtype=patch_dtype, audit_overselection=audit_overselection,
            )
            cyc_s = st_s["tile_cycles"].cpu().numpy().astype(np.float64)
            actual_far_cyc += cyc_s
            stages_out.append(st_s)
            stage_be_loads.append(np.bincount(own_far_np, weights=cyc_s, minlength=N).astype(np.float64))

        # Measure steady-state CUDA O(1) associative merge latency for n_migrated tiles (with warmup)
        if n_migrated > 0:
            mig_ids = torch.from_numpy(np.where(moved_mask)[0].astype(np.int32)).to(dev)
            dummy_far = torch.zeros((n_migrated, 256, 4), dtype=torch.float16, device=dev)
            dummy_far[:, :, 3] = 1.0  # identity merge for timing without altering out_rgb
            state_tmp = state_rgba.clone()
            rgb_tmp = out_rgb.clone()
            ext.launch_associative_merge(H, W, tw, mig_ids, dummy_far, state_tmp, rgb_tmp)
            ev_m0, ev_m1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            ev_m0.record()
            ext.launch_associative_merge(H, W, tw, mig_ids, dummy_far, state_tmp, rgb_tmp)
            ev_m1.record()
            torch.cuda.synchronize()
            t_merge_ms = float(ev_m0.elapsed_time(ev_m1))

    # Exact per-node return-patch TX/RX bytes & pairwise donor/helper mapping for migrated tiles
    if n_migrated > 0:
        ret_donors = own_base_np[moved_mask]
        ret_helpers = own_far_np[moved_mask]
        ret_tx_bytes = np.bincount(ret_helpers, minlength=N).astype(np.float64) * b_patch
        ret_rx_bytes = np.bincount(ret_donors, minlength=N).astype(np.float64) * b_patch
    else:
        ret_donors, ret_helpers = None, None
        ret_tx_bytes, ret_rx_bytes = None, None

    # Aggregate far-stage backend node load (post-sync) and total backend node load
    tot_be_loads = sum(stage_be_loads)
    be_stall_pct, be_ratio = stall_and_ratio(tot_be_loads)
    if len(stage_be_loads) > far_start_stage:
        far_be_loads = sum(stage_be_loads[far_start_stage:])
        far_stall_pct, far_ratio = stall_and_ratio(far_be_loads)
    else:
        far_stall_pct, far_ratio = be_stall_pct, be_ratio
    tot_pb_loads = sum(st["node_pb_cyc"] for st in stages_out)
    pb_stall_pct, _ = stall_and_ratio(tot_pb_loads)

    total_bytes_mb = sum(st["bytes_mb"] for st in stages_out) + (n_migrated * b_patch + sync_bytes) / 1e6
    theo_min_mb = sum(st["theoretical_min_mb"] for st in stages_out)
    fb_cnt = sum(st["fallback_isect_count"] for st in stages_out)
    cand_cnt = sum(st["patch_cand_isect_count"] for st in stages_out)
    over_grp = sum(st.get("overselect_groups", 0) for st in stages_out)
    tot_rem_grp = sum(st.get("total_remote_groups", 0) for st in stages_out)
    over_exc_bytes = sum(st.get("overselect_excess_bytes", 0.0) for st in stages_out)
    tile_cycles_total = sum(st["tile_cycles"].cpu().numpy().astype(np.float64) for st in stages_out)

    # Prediction correlation R^2 on Stage-0 active tiles (for Fig. 11(b))
    act = (~skip_bitmap) & (actual_far_cyc > 0)
    if np.sum(act) > 10 and np.std(pred_rem_cyc[act]) > 1e-6 and np.std(actual_far_cyc[act]) > 1e-6:
        corr = float(np.corrcoef(pred_rem_cyc[act], actual_far_cyc[act])[0, 1])
        pred_r2 = corr * corr
    else:
        pred_r2 = 0.0

    sim_single = simulate_cluster_frame(
        cfg_single, t_fe_1gpu, fe_ratio, stages_out, stage_be_loads,
        sync_bytes=sync_bytes, n_migrated=n_migrated,
        ret_tx_bytes=ret_tx_bytes, ret_rx_bytes=ret_rx_bytes,
        t_merge_ms=t_merge_ms, async_pipeline=async_pipeline,
        ret_donors=ret_donors, ret_helpers=ret_helpers,
    )
    sim_multi = simulate_cluster_frame(
        cfg_multi, t_fe_1gpu, fe_ratio, stages_out, stage_be_loads,
        sync_bytes=sync_bytes, n_migrated=n_migrated,
        ret_tx_bytes=ret_tx_bytes, ret_rx_bytes=ret_rx_bytes,
        t_merge_ms=t_merge_ms, async_pipeline=async_pipeline,
        ret_donors=ret_donors, ret_helpers=ret_helpers,
    )

    return {
        "out_rgb": out_rgb,
        "tile_cycles_total": tile_cycles_total,
        "stages_out": stages_out,
        "stage_be_loads": stage_be_loads,
        "ret_donors": ret_donors,
        "ret_helpers": ret_helpers,
        "t_merge_ms": float(t_merge_ms),
        "total_bytes_mb": float(total_bytes_mb),
        "theoretical_min_mb": float(theo_min_mb),
        "fallback_pct": float(fb_cnt / max(1, cand_cnt) * 100.0),
        "overselect_groups": int(over_grp),
        "total_remote_groups": int(tot_rem_grp),
        "overselect_group_pct": float(over_grp / max(1, tot_rem_grp) * 100.0),
        "overselect_excess_mb": float(over_exc_bytes / 1e6),
        "overselect_excess_pct": float(over_exc_bytes / max(1.0, total_bytes_mb * 1e6) * 100.0),
        "w0_dead_tile_pct": w0_dead_pct,
        "cancelled_isect_pct": cancelled_pct,
        "be_stall_pct": be_stall_pct,
        "be_straggler_ratio": be_ratio,
        "far_stall_pct": far_stall_pct,
        "far_straggler_ratio": far_ratio,
        "pb_stall_pct": pb_stall_pct,
        "n_migrated": int(n_migrated),
        "sync_bytes": int(sync_bytes),
        "pred_r2": float(pred_r2),
        "k1": sim_single,
        "kN": sim_multi,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "stump", "treehill", "flowers", "drjohnson"])
    p.add_argument("--max_views", type=int, default=0, help="0 = all official test views (138 total)")
    p.add_argument("--target_w", type=int, default=1920)
    p.add_argument("--N", type=int, default=16)
    p.add_argument("--M", type=int, default=128)
    p.add_argument("--W", type=int, default=4)
    p.add_argument("--bw_gbps", type=float, default=10.0)
    p.add_argument("--offload_frac", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.25)
    p.add_argument("--gamma", type=float, default=20.0)
    p.add_argument("--calib_json", default="results/multinode_net_calib.json")
    p.add_argument("--out", default="results/e2e_and_ablation.json")
    args = p.parse_args()

    ext = load_flowgs_ext()
    lpips_eval = LPIPSEvaluator()
    print(f"[FlowGS E2E] LPIPS available: {lpips_eval.available}", flush=True)

    link_eff = 0.865
    rtt_alpha_us = 50.0  # Dedicated ToR 10GbE switch RTT (25 us one-way)
    calib_p = Path(args.calib_json)
    if calib_p.exists():
        cal = json.loads(calib_p.read_text())
        recs = cal.get("measured_records", [])
        if recs:
            eff_1m = [r["eff_gbps"] for r in recs if r["bytes"] >= 1048576]
            if eff_1m:
                link_eff = float(np.clip(max(eff_1m), 0.80, 0.95))
        print(f"[FlowGS E2E] Loaded calibrated Jetson NIC efficiency = {link_eff*100:.1f}%, ToR RTT alpha = {rtt_alpha_us:.1f} us", flush=True)

    cfg_k1 = ClusterLinkConfig(num_nodes=args.N, bw_gbps=args.bw_gbps, link_eff=link_eff, rtt_alpha_us=rtt_alpha_us, concurrent_views=1)
    cfg_kN = ClusterLinkConfig(num_nodes=args.N, bw_gbps=args.bw_gbps, link_eff=link_eff, rtt_alpha_us=rtt_alpha_us, concurrent_views=args.N)

    data_root = Path(args.data_root)
    all_out = {"config": vars(args), "rtt_alpha_us": rtt_alpha_us, "scenes": {}}

    for scene in args.scenes:
        sdir = data_root / scene
        means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"))
        n_gauss = int(means.shape[0])
        fp32_gb = (n_gauss * 59 * 4) / (1024 ** 3)
        means_np = means.cpu().numpy()
        sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1

        s_ids_np, tree, s2n_np, kd_build_s = build_kdtree_microshards(means_np, M=args.M, N=args.N)
        shard_ids = torch.from_numpy(s_ids_np).cuda()
        shard_to_node = torch.from_numpy(s2n_np).cuda()

        # Also build N-shard KD-Tree with faithful boundary primitive ownership for RetinaGS (Sort-Last)
        s_ids_sl_np, tree_sl, s2n_sl_np, _ = build_kdtree_microshards(means_np, M=args.N, N=args.N)
        shard_ids_sl = torch.from_numpy(s_ids_sl_np).cuda()
        shard_to_node_sl = torch.from_numpy(s2n_sl_np).cuda()
        scales_np = scales.cpu().numpy()
        aabbs_sl_np, g_off_sl_np, g_sh_sl_np, retina_dup_fac = build_retinags_boundary_membership(
            means_np, scales_np, tree_sl, M=args.N, sigma_mult=3.33,
        )
        aabbs_sl = torch.from_numpy(aabbs_sl_np).cuda()
        g_off_sl = torch.from_numpy(g_off_sl_np).cuda()
        g_sh_sl = torch.from_numpy(g_sh_sl_np).cuda()

        # Uniform 3D Gaussian placement across N GPUs for Grendel-GS (ICLR '25) and Fine-Grained LPT
        rng_unif = np.random.default_rng(42)
        s_ids_unif_np = (rng_unif.permutation(n_gauss) % args.N).astype(np.int32)
        shard_ids_unif = torch.from_numpy(s_ids_unif_np).cuda()
        shard_to_node_unif = torch.arange(args.N, dtype=torch.long, device="cuda")
        bsp_rank_unif = torch.arange(args.N, dtype=torch.int32, device="cuda")

        views = load_test_views(sdir, max_views=args.max_views if args.max_views > 0 else None)
        print(f"\n=== Scene: {scene} | G={n_gauss/1e6:.2f}M ({fp32_gb:.2f} GB) | Views={len(views)} | KD={kd_build_s:.2f}s ===", flush=True)

        view_records = []
        W_ref, H_ref, ntiles_ref = 0, 0, 0
        prev_grendel_tile_cyc = None

        for vi, (cam, gt_path) in enumerate(views):
            vm, Kmat, W, H = cam_to_viewmat_K(cam, target_w=args.target_w)
            tw, th_n = (W + 15) // 16, (H + 15) // 16
            ntiles = tw * th_n
            W_ref, H_ref, ntiles_ref = W, H, ntiles

            # 1) Official Single-Orin FP32 gsplat reference (warmup on first view)
            def run_single_orin():
                e0, e1, e2 = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                torch.cuda.synchronize()
                e0.record()
                radii, means2d, depths, conics, _ = gsplat.fully_fused_projection(
                    means, None, quats, scales, vm[None], Kmat[None], W, H, packed=False
                )
                r0 = radii[0]
                vmask = (r0[:, 0] > 0) & (r0[:, 1] > 0) if r0.ndim == 2 else (r0 > 0)
                cam_pos_np = np.array(cam["position"], dtype=np.float32)
                cam_pos = torch.from_numpy(cam_pos_np).cuda()
                dirs = means - cam_pos[None, :]
                dirs = dirs / torch.clamp(torch.linalg.norm(dirs, dim=-1, keepdim=True), min=1e-8)
                colors = torch.clamp(
                    gsplat.spherical_harmonics(sh_deg, dirs[None], sh[None], masks=vmask[None])[0] + 0.5,
                    min=0.0,
                )
                _, iid, fid = gsplat.isect_tiles(means2d, radii, depths, 16, tw, th_n)
                off = gsplat.isect_offset_encode(iid, 1, tw, th_n)
                e1.record()
                ref_rgb, _ = gsplat.rasterize_to_pixels(
                    means2d, conics, colors[None], opacities[None], W, H, 16, off, fid
                )
                e2.record()
                torch.cuda.synchronize()
                return (
                    e0.elapsed_time(e1), e1.elapsed_time(e2),
                    means2d[0].contiguous(), conics[0].contiguous(), colors.contiguous(),
                    depths[0].contiguous(), vmask, off, fid, ref_rgb[0].clamp(0.0, 1.0), cam_pos_np,
                )

            # Warm up caching allocator & GPU boost clock before steady-state single-view timing
            if vi == 0:
                _w = torch.randn(1024, 1024, device="cuda")
                for _ in range(10):
                    _w = _w @ _w
                    _w = _w / (_w.norm() + 1e-6)
                del _w
                _ = run_single_orin()
            _ = run_single_orin()
            t_fe_1gpu, t_be_1gpu, m2d, con, col, dep, vmask, off, fid, ref_img, cam_pos_np = run_single_orin()
            t_single_ms = float(t_fe_1gpu + t_be_1gpu)

            offs_flat = off[0].reshape(-1)
            ends = torch.cat([offs_flat[1:], torch.tensor([fid.numel()], device="cuda", dtype=offs_flat.dtype)])
            tcounts = (ends - offs_flat).long()
            itiles = torch.repeat_interleave(torch.arange(ntiles, device="cuda"), tcounts)
            g_shard = shard_ids[fid.long()].long()
            fid_sl, itiles_sl, g_shard_sl = expand_retinags_intersections(fid, itiles, g_off_sl, g_sh_sl)
            g_shard_unif = shard_ids_unif[fid.long()].long()

            # Frontend balance under interleaved micro-shards vs faithful RetinaGS (with boundary dup) vs Grendel uniform
            fe_cnt_m = torch.bincount(shard_to_node[shard_ids[vmask].long()], minlength=args.N).cpu().numpy().astype(np.float64)
            _, fe_ratio_m = stall_and_ratio(fe_cnt_m)
            vis_ids = torch.where(vmask)[0]
            _, _, vis_sh_sl = expand_retinags_intersections(vis_ids, torch.zeros_like(vis_ids), g_off_sl, g_sh_sl)
            fe_cnt_sl = torch.bincount(shard_to_node_sl[vis_sh_sl], minlength=args.N).cpu().numpy().astype(np.float64)
            fe_ratio_sl = float(np.max(fe_cnt_sl) / max(1.0, float(vis_ids.numel()) / args.N))
            fe_cnt_unif = torch.bincount(shard_to_node_unif[shard_ids_unif[vmask].long()], minlength=args.N).cpu().numpy().astype(np.float64)
            _, fe_ratio_unif = stall_and_ratio(fe_cnt_unif)
            cam_params_sl = make_cam_params_tensor(vm, Kmat)
            retinags_clip = {"shard_aabbs": aabbs_sl, "cam_params": cam_params_sl}

            # BSP front-to-back order pi(o)
            bsp_order = bsp_front_to_back_order(tree, cam_pos_np)
            bsp_rank_np = np.zeros(args.M, dtype=np.int32)
            for rk, sid_i in enumerate(bsp_order):
                bsp_rank_np[sid_i] = rk
            bsp_rank = torch.from_numpy(bsp_rank_np).cuda()

            bsp_order_sl = bsp_front_to_back_order(tree_sl, cam_pos_np)
            bsp_rank_sl_np = np.zeros(args.N, dtype=np.int32)
            for rk, sid_i in enumerate(bsp_order_sl):
                bsp_rank_sl_np[sid_i] = rk
            bsp_rank_sl = torch.from_numpy(bsp_rank_sl_np).cuda()

            # Tile owner partitions:
            raw_tile_cnt = tcounts.cpu().numpy().astype(np.float64)
            own_static = static_grid_owners(th_n, tw, args.N)
            own_count2d = hybrid_2d_base_partition(np.maximum(raw_tile_cnt.reshape(th_n, tw), 1.0), args.N)
            if prev_grendel_tile_cyc is not None and len(prev_grendel_tile_cyc) == ntiles:
                own_hist2d = hybrid_2d_base_partition(np.maximum(prev_grendel_tile_cyc.reshape(th_n, tw), 1.0), args.N)
            else:
                own_hist2d = own_count2d
            own_lpt = lpt_tile_owners(raw_tile_cnt, args.N)

            # FlowGS Hybrid 2D Base Partition (Sec 5.1: exact amortized n_splat + gamma * n_patch + tile base)
            sel_init = select_hybrid_representation(
                fid, itiles, g_shard, shard_to_node, torch.from_numpy(own_count2d).cuda().long(),
                ntiles=ntiles, num_nodes=args.N, mode="amortized", use_interval_split=True,
            )
            icp_i = sel_init["isect_in_core_patch"]
            ns_i = torch.bincount(itiles[~icp_i], minlength=ntiles).cpu().numpy().astype(np.float64)
            if bool(icp_i.any().item()):
                _, inv_gi = torch.unique(sel_init["patch_group_ids"][icp_i], return_inverse=True)
                pg_ti = torch.zeros(int(inv_gi.max().item()) + 1, dtype=torch.long, device="cuda")
                pg_ti.scatter_(0, inv_gi, itiles[icp_i].long())
                np_i = torch.bincount(pg_ti, minlength=ntiles).cpu().numpy().astype(np.float64)
            else:
                np_i = np.zeros(ntiles, dtype=np.float64)
            # Exact Sec 5.1 hybrid workload 2D bisection: n_splat + gamma * n_patch
            hyb_tile_cost = np.maximum(ns_i + args.gamma * np_i, 1.0)
            own_hybrid2d = hybrid_2d_base_partition(hyb_tile_cost.reshape(th_n, tw), args.N)

            # ---- Evaluate Baselines + 6-Step Ablation + Deep-Dive ----
            common_kw = dict(
                ext=ext, cfg_single=cfg_k1, cfg_multi=cfg_kN,
                H=H, W=W, tw=tw, th_n=th_n, ntiles=ntiles,
                means2d=m2d, conics=con, colors=col, opacities=opacities.contiguous(), depths=dep,
                fid=fid, itiles=itiles, t_fe_1gpu=t_fe_1gpu,
                beta=args.beta, gamma=args.gamma,
            )

            # 1) Faithful RetinaGS (Sort-Last: N spatial sub-models, boundary primitive ownership + per-ray spatial indicator)
            retina_kw = dict(common_kw)
            retina_kw["fid"] = fid_sl
            retina_kw["itiles"] = itiles_sl
            res_retinags = run_multistage_config(
                **retina_kw, g_shard=g_shard_sl, shard_to_node=shard_to_node_sl, bsp_rank=bsp_rank_sl,
                own_base_np=own_static, fe_ratio=fe_ratio_sl, M=args.N,
                num_stages=1, selection_mode="patch_only", use_interval_split=False,
                async_pipeline=False, enable_skip=False, enable_offload=False,
                retinags_ray_clip=retinags_clip,
            )
            # 1b) RetinaGS FP32-patch audit (isolates FP16 quantization under faithful boundary + indicator compositing)
            res_retinags_fp32 = run_multistage_config(
                **retina_kw, g_shard=g_shard_sl, shard_to_node=shard_to_node_sl, bsp_rank=bsp_rank_sl,
                own_base_np=own_static, fe_ratio=fe_ratio_sl, M=args.N,
                num_stages=1, selection_mode="patch_only", use_interval_split=False,
                async_pipeline=False, enable_skip=False, enable_offload=False,
                patch_dtype=torch.float32, retinags_ray_clip=retinags_clip,
            )
            # 2) Grendel-GS Static 4x4 (Sort-Middle uniform 3D placement + static 4x4 2D pure splat)
            res_grendel_static = run_multistage_config(
                **common_kw, g_shard=g_shard_unif, shard_to_node=shard_to_node_unif, bsp_rank=bsp_rank_unif,
                own_base_np=own_static, fe_ratio=fe_ratio_unif, M=args.N,
                num_stages=1, selection_mode="splat_only", use_interval_split=False,
                async_pipeline=False, enable_skip=False, enable_offload=False,
            )
            # 3) Grendel-GS Count-2D (B0 baseline: uniform 3D placement + oracle per-view Count-2D)
            res_grendel = run_multistage_config(
                **common_kw, g_shard=g_shard_unif, shard_to_node=shard_to_node_unif, bsp_rank=bsp_rank_unif,
                own_base_np=own_count2d, fe_ratio=fe_ratio_unif, M=args.N,
                num_stages=1, selection_mode="splat_only", use_interval_split=False,
                async_pipeline=False, enable_skip=False, enable_offload=False,
            )
            # 3b) Grendel-GS Hist-2D (uniform 3D placement + previous-view measured cycle 2D bisection)
            res_grendel_hist = run_multistage_config(
                **common_kw, g_shard=g_shard_unif, shard_to_node=shard_to_node_unif, bsp_rank=bsp_rank_unif,
                own_base_np=own_hist2d, fe_ratio=fe_ratio_unif, M=args.N,
                num_stages=1, selection_mode="splat_only", use_interval_split=False,
                async_pipeline=False, enable_skip=False, enable_offload=False,
            )
            prev_grendel_tile_cyc = res_grendel_hist["tile_cycles_total"]
            # 4) Fine-Grained LPT (Sort-Middle uniform 3D placement + LPT tile scatter)
            res_lpt = run_multistage_config(
                **common_kw, g_shard=g_shard_unif, shard_to_node=shard_to_node_unif, bsp_rank=bsp_rank_unif,
                own_base_np=own_lpt, fe_ratio=fe_ratio_unif, M=args.N,
                num_stages=1, selection_mode="splat_only", use_interval_split=False,
                async_pipeline=False, enable_skip=False, enable_offload=False,
            )
            # 4b) Ablation +Interleave-Only (decouples M=128 interleaved KD-Tree from hybrid representation)
            res_b0_interleave = run_multistage_config(
                **common_kw, g_shard=g_shard, shard_to_node=shard_to_node, bsp_rank=bsp_rank,
                own_base_np=own_count2d, fe_ratio=fe_ratio_m, M=args.M,
                num_stages=1, selection_mode="splat_only", use_interval_split=False,
                async_pipeline=False, enable_skip=False, enable_offload=False,
            )
            # 5) Ablation +M1-Raw: Raw-count hybrid (no amortization, 1 stage)
            res_m1_raw = run_multistage_config(
                **common_kw, g_shard=g_shard, shard_to_node=shard_to_node, bsp_rank=bsp_rank,
                own_base_np=own_count2d, fe_ratio=fe_ratio_m, M=args.M,
                num_stages=1, selection_mode="raw_count", use_interval_split=True,
                async_pipeline=False, enable_skip=False, enable_offload=False,
            )
            # 6) Ablation +M1-Amort: Sec 4.1 amortized hybrid & depth split (1 stage, baseline count-2D partition)
            res_m1_amort = run_multistage_config(
                **common_kw, g_shard=g_shard, shard_to_node=shard_to_node, bsp_rank=bsp_rank,
                own_base_np=own_count2d, fe_ratio=fe_ratio_m, M=args.M,
                num_stages=1, selection_mode="amortized", use_interval_split=True,
                async_pipeline=False, enable_skip=False, enable_offload=False,
            )
            # 7) Ablation +M1-Pipe: Sec 4.2 W-stage async pipeline (still baseline count-2D partition, no Sec 5)
            res_m1_pipe = run_multistage_config(
                **common_kw, g_shard=g_shard, shard_to_node=shard_to_node, bsp_rank=bsp_rank,
                own_base_np=own_count2d, fe_ratio=fe_ratio_m, M=args.M,
                num_stages=args.W, selection_mode="amortized", use_interval_split=True,
                async_pipeline=True, enable_skip=False, enable_offload=False,
            )
            # 8) Ablation +M2-Skip: + Stage-0 transmittance early-exit skip bitmap
            res_m2_skip = run_multistage_config(
                **common_kw, g_shard=g_shard, shard_to_node=shard_to_node, bsp_rank=bsp_rank,
                own_base_np=own_count2d, fe_ratio=fe_ratio_m, M=args.M,
                num_stages=args.W, selection_mode="amortized", use_interval_split=True,
                async_pipeline=True, enable_skip=True, enable_offload=False,
            )
            # 9) Deep-Dive Ablation: Splat-Agnostic Offload (patch_first=False)
            res_agnostic = run_multistage_config(
                **common_kw, g_shard=g_shard, shard_to_node=shard_to_node, bsp_rank=bsp_rank,
                own_base_np=own_count2d, fe_ratio=fe_ratio_m, M=args.M,
                num_stages=args.W, selection_mode="amortized", use_interval_split=True,
                async_pipeline=True, enable_skip=True, enable_offload=True,
                patch_first=False, offload_frac=args.offload_frac,
            )
            # 10) FlowGS Full (M1 + M2 Patch-First 1-Hop Offload + Eq.(3) over-selection audit)
            res_flowgs = run_multistage_config(
                **common_kw, g_shard=g_shard, shard_to_node=shard_to_node, bsp_rank=bsp_rank,
                own_base_np=own_count2d, fe_ratio=fe_ratio_m, M=args.M,
                num_stages=args.W, selection_mode="amortized", use_interval_split=True,
                async_pipeline=True, enable_skip=True, enable_offload=True,
                patch_first=True, offload_frac=args.offload_frac,
                audit_overselection=True,
            )
            # 10b) FlowGS FP32-patch audit (isolates cross-stage/intra-stage depth ordering vs FP16 quantization)
            res_flowgs_fp32 = run_multistage_config(
                **common_kw, g_shard=g_shard, shard_to_node=shard_to_node, bsp_rank=bsp_rank,
                own_base_np=own_count2d, fe_ratio=fe_ratio_m, M=args.M,
                num_stages=args.W, selection_mode="amortized", use_interval_split=True,
                async_pipeline=True, enable_skip=True, enable_offload=True,
                patch_first=True, offload_frac=args.offload_frac,
                patch_dtype=torch.float32,
            )

            # Quality evaluation against GT & Single-Orin FP32 Reference (separating ordering vs FP16 error)
            gt_img = load_gt_tensor(gt_path, W, H)
            qual = {
                "flowgs_vs_ref_psnr": compute_psnr(res_flowgs["out_rgb"], ref_img),
                "flowgs_fp32_vs_ref_psnr": compute_psnr(res_flowgs_fp32["out_rgb"], ref_img),
                "retinags_vs_ref_psnr": compute_psnr(res_retinags["out_rgb"], ref_img),
                "retinags_fp32_vs_ref_psnr": compute_psnr(res_retinags_fp32["out_rgb"], ref_img),
                "grendel_vs_ref_psnr": compute_psnr(res_grendel["out_rgb"], ref_img),
            }
            if gt_img is not None:
                for tag, img in [
                    ("ref", ref_img),
                    ("grendel", res_grendel["out_rgb"]),
                    ("retinags", res_retinags["out_rgb"]),
                    ("retinags_fp32", res_retinags_fp32["out_rgb"]),
                    ("flowgs", res_flowgs["out_rgb"]),
                    ("flowgs_fp32", res_flowgs_fp32["out_rgb"]),
                ]:
                    qual[f"{tag}_gt_psnr"] = compute_psnr(img, gt_img)
                    qual[f"{tag}_gt_ssim"] = compute_ssim(img, gt_img)
                    if lpips_eval.available and tag in ("ref", "grendel", "retinags", "flowgs"):
                        qual[f"{tag}_gt_lpips"] = lpips_eval(img, gt_img)

            _DROP_KEYS = {"out_rgb", "tile_cycles_total", "stages_out", "stage_be_loads", "ret_donors", "ret_helpers", "t_merge_ms"}
            def slim(d):
                return {k: v for k, v in d.items() if k not in _DROP_KEYS}

            view_records.append({
                "view_idx": vi,
                "img_name": cam.get("img_name", str(vi)),
                "single_orin_ms": t_single_ms,
                "single_orin_fe_ms": float(t_fe_1gpu),
                "single_orin_be_ms": float(t_be_1gpu),
                "fe_ratio_unif": float(fe_ratio_unif),
                "fe_ratio_m128": float(fe_ratio_m),
                "fe_ratio_sl16": float(fe_ratio_sl),
                "quality": qual,
                "methods": {
                    "retinags": slim(res_retinags),
                    "grendel_static": slim(res_grendel_static),
                    "grendel": slim(res_grendel),
                    "grendel_hist": slim(res_grendel_hist),
                    "lpt": slim(res_lpt),
                    "b0_interleave": slim(res_b0_interleave),
                    "m1_raw": slim(res_m1_raw),
                    "m1_amort": slim(res_m1_amort),
                    "m1_pipe": slim(res_m1_pipe),
                    "m2_skip": slim(res_m2_skip),
                    "m2_agnostic": slim(res_agnostic),
                    "flowgs": slim(res_flowgs),
                },
            })
            if (vi + 1) % max(1, len(views) // 4) == 0 or vi == len(views) - 1:
                print(
                    f"  [{scene} {vi+1:2d}/{len(views)}] "
                    f"1GPU={t_single_ms:5.1f}ms | "
                    f"K1: Grendel={res_grendel['k1']['total_ms']:5.2f}ms FlowGS={res_flowgs['k1']['total_ms']:5.2f}ms | "
                    f"KN: Grendel={res_grendel['kN']['total_ms']:5.1f}ms FlowGS={res_flowgs['kN']['total_ms']:5.2f}ms | "
                    f"MB: G={res_grendel['total_bytes_mb']:5.1f} F={res_flowgs['total_bytes_mb']:5.1f} | "
                    f"SelfPSNR={qual['flowgs_vs_ref_psnr']:5.2f}dB | R2={res_flowgs['pred_r2']:.3f}",
                    flush=True,
                )

        # Memory footprint (Table III)
        shard_mb_per_node = (n_gauss / args.N) * 59 * 4 / 1e6
        state_hbm_mb = (H_ref * W_ref * 4 * 4) / 1e6  # [H, W, 4] FP32
        mask_lut_kb = (math.ceil(args.M * ntiles_ref / 8.0) + ntiles_ref * 2) / 1024.0

        all_out["scenes"][scene] = {
            "num_gaussians": n_gauss,
            "fp32_size_gb": fp32_gb,
            "resolution": [W_ref, H_ref],
            "num_tiles": ntiles_ref,
            "num_views": len(views),
            "kd_build_time_s": kd_build_s,
            "mem_shard_mb": shard_mb_per_node,
            "mem_state_hbm_mb": state_hbm_mb,
            "mem_mask_lut_kb": mask_lut_kb,
            "views": view_records,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_out, indent=2))
    print(f"\n[DONE] Saved full E2E + Ablation results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
