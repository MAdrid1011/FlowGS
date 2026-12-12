#!/usr/bin/env python3
"""
FlowGS Sensitivity & Scalability Evaluation Driver (Fig. 12 & Fig. 13).

Sweeps on NVIDIA Jetson AGX Orin 64GB:
  1) Sensitivity (Fig. 12):
     - Micro-shard count M in {16, 64, 128, 256, 512}
     - Depth-stage count W in {1, 2, 3, 4, 6}
     - Offload budget frac in {0.0, 0.02, 0.05, 0.10, 0.20} & beta in {0.0, 0.15, 0.25, 0.40, 0.60}
  2) Scalability (Fig. 13):
     - Cluster strong scaling N in {4, 8, 16, 32}
     - Network bandwidth scaling bw_gbps in {5, 10, 25, 40}
     - Resolution scaling target_w in {1280, 1920, 2560, 3840} (720p, 1080p, 2K, 4K)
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
from flowgs.io_utils import load_ply, load_test_views, cam_to_viewmat_K
from flowgs.kd_partition import build_kdtree_microshards, bsp_front_to_back_order, build_retinags_boundary_membership
from flowgs.stage_pipeline import make_cam_params_tensor, expand_retinags_intersections
from flowgs.transmittance_sched import hybrid_2d_base_partition, static_grid_owners
from flowgs.cluster_model import ClusterLinkConfig, stall_and_ratio
from benchmarks.run_e2e_and_ablation import run_multistage_config


def project_view(means, quats, scales, sh, sh_deg, cam, target_w):
    vm, Kmat, W, H = cam_to_viewmat_K(cam, target_w=target_w)
    tw, th_n = (W + 15) // 16, (H + 15) // 16
    ntiles = tw * th_n
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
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
    torch.cuda.synchronize()
    t_fe = float(e0.elapsed_time(e1))
    offs_flat = off[0].reshape(-1)
    ends = torch.cat([offs_flat[1:], torch.tensor([fid.numel()], device="cuda", dtype=offs_flat.dtype)])
    tcounts = (ends - offs_flat).long()
    itiles = torch.repeat_interleave(torch.arange(ntiles, device="cuda"), tcounts)
    return {
        "W": W, "H": H, "tw": tw, "th_n": th_n, "ntiles": ntiles,
        "t_fe": t_fe, "m2d": means2d[0].contiguous(), "con": conics[0].contiguous(),
        "col": colors.contiguous(), "dep": depths[0].contiguous(), "vmask": vmask,
        "fid": fid, "itiles": itiles, "tcounts": tcounts, "cam_pos_np": cam_pos_np,
        "cam_params": make_cam_params_tensor(vm, Kmat),
    }


def make_hybrid_base(g_shard, itiles, ntiles, th_n, tw, N, gamma=15.0):
    pt_all = g_shard.long() * ntiles + itiles.long()
    u_pt, _, c_pt = torch.unique(pt_all, return_inverse=True, return_counts=True)
    pt_t = u_pt % ntiles
    dense_pt = c_pt > (2048.0 / 48.0)
    hyb_w = torch.zeros(ntiles, dtype=torch.float32, device="cuda")
    if bool(dense_pt.any().item()):
        hyb_w.scatter_add_(0, pt_t[dense_pt], torch.full((int(dense_pt.sum().item()),), gamma, device="cuda"))
    if bool((~dense_pt).any().item()):
        hyb_w.scatter_add_(0, pt_t[~dense_pt], c_pt[~dense_pt].float())
    return hybrid_2d_base_partition(np.maximum(hyb_w.cpu().numpy().astype(np.float64).reshape(th_n, tw), 1.0), N)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "drjohnson"])
    p.add_argument("--num_views", type=int, default=12)
    p.add_argument("--calib_json", default="results/multinode_net_calib.json")
    p.add_argument("--out", default="results/sens_and_scale.json")
    args = p.parse_args()

    ext = load_flowgs_ext()
    link_eff = 0.865
    rtt_alpha_us = 50.0
    if Path(args.calib_json).exists():
        cal = json.loads(Path(args.calib_json).read_text())
        eff_1m = [r["eff_gbps"] for r in cal.get("measured_records", []) if r["bytes"] >= 1048576]
        if eff_1m:
            link_eff = float(np.clip(max(eff_1m), 0.80, 0.95))

    data_root = Path(args.data_root)
    out = {
        "config": vars(args),
        "rtt_alpha_us": rtt_alpha_us,
        "sens_M": {},
        "sens_W": {},
        "sens_offload": {},
        "sens_beta": {},
        "scale_N": {},
        "scale_bw": {},
        "scale_res": {},
    }

    for scene in args.scenes:
        sdir = data_root / scene
        means, quats, scales, opacities, sh = load_ply(str(sdir / "point_cloud.ply"))
        means_np = means.cpu().numpy()
        scales_np = scales.cpu().numpy()
        sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1
        views_all = load_test_views(sdir, max_views=None)
        if args.num_views > 0 and args.num_views < len(views_all):
            idxs = np.linspace(0, len(views_all) - 1, args.num_views, dtype=int)
            views = [views_all[i] for i in idxs]
        else:
            views = views_all
        print(f"\n=== Sens & Scale: {scene} ({len(views)} views) ===", flush=True)

        # Warmup GPU clocks + CUDA projection caching allocator across first 3 views before timing
        _w = torch.randn(1024, 1024, device="cuda")
        for _ in range(12):
            _w = _w @ _w
            _w = _w / (_w.norm() + 1e-6)
        del _w
        for cam_w, _ in views_all[:3]:
            _ = project_view(means, quats, scales, sh, sh_deg, cam_w, 1920)
        torch.cuda.synchronize()
        proj_all_1080 = []
        for cam, _ in views_all:
            pv_a = project_view(means, quats, scales, sh, sh_deg, cam, 1920)
            pv_b = project_view(means, quats, scales, sh, sh_deg, cam, 1920)
            pv_b["t_fe"] = min(pv_a["t_fe"], pv_b["t_fe"])
            del pv_a
            proj_all_1080.append(pv_b)
        if args.num_views > 0 and args.num_views < len(views_all):
            idxs = np.linspace(0, len(views_all) - 1, args.num_views, dtype=int)
            proj_1080 = [proj_all_1080[i] for i in idxs]
        else:
            proj_1080 = proj_all_1080

        def eval_setting(N=16, M=128, W=4, bw=10.0, offload_frac=0.05, beta=0.25, gamma=20.0, mode="amortized", proj_list=None, async_p=True, skip=True, off=True, uniform_shards=False):
            if proj_list is None:
                proj_list = proj_1080
            if uniform_shards:
                rng_u = np.random.default_rng(42)
                s_ids_np = (rng_u.permutation(means_np.shape[0]) % N).astype(np.int32)
                s_ids_g = torch.from_numpy(s_ids_np).cuda()
                s2n_g = torch.arange(N, dtype=torch.long, device="cuda")
                tree = None
                M = N
            else:
                s_ids_np, tree, s2n_np, _ = build_kdtree_microshards(means_np, M=M, N=N)
                s_ids_g = torch.from_numpy(s_ids_np).cuda()
                s2n_g = torch.from_numpy(s2n_np).cuda()
            retina_clip_aabbs, g_off_sl, g_sh_sl = None, None, None
            if mode == "patch_only" and tree is not None:
                aabbs_np, g_off_np, g_sh_np, _ = build_retinags_boundary_membership(
                    means_np, scales_np, tree, M=M, sigma_mult=3.33,
                )
                retina_clip_aabbs = torch.from_numpy(aabbs_np).cuda()
                g_off_sl = torch.from_numpy(g_off_np).cuda()
                g_sh_sl = torch.from_numpy(g_sh_np).cuda()
            cfg1 = ClusterLinkConfig(num_nodes=N, bw_gbps=bw, link_eff=link_eff, rtt_alpha_us=rtt_alpha_us, concurrent_views=1)
            cfgN = ClusterLinkConfig(num_nodes=N, bw_gbps=bw, link_eff=link_eff, rtt_alpha_us=rtt_alpha_us, concurrent_views=N)
            rows = []
            for pv in proj_list:
                if retina_clip_aabbs is not None:
                    fid_use, itiles_use, g_sh = expand_retinags_intersections(pv["fid"], pv["itiles"], g_off_sl, g_sh_sl)
                    vis_ids = torch.where(pv["vmask"])[0]
                    _, _, vis_sh = expand_retinags_intersections(vis_ids, torch.zeros_like(vis_ids), g_off_sl, g_sh_sl)
                    fe_cnt = torch.bincount(s2n_g[vis_sh], minlength=N).cpu().numpy().astype(np.float64)
                    fe_r = float(np.max(fe_cnt) / max(1.0, float(vis_ids.numel()) / N))
                    rc_dict = {"shard_aabbs": retina_clip_aabbs, "cam_params": pv["cam_params"]}
                else:
                    fid_use, itiles_use = pv["fid"], pv["itiles"]
                    g_sh = s_ids_g[pv["fid"].long()].long()
                    fe_cnt = torch.bincount(s2n_g[s_ids_g[pv["vmask"]].long()], minlength=N).cpu().numpy().astype(np.float64)
                    _, fe_r = stall_and_ratio(fe_cnt)
                    rc_dict = None
                if tree is None:
                    bsp_rk = torch.arange(N, dtype=torch.int32, device="cuda")
                else:
                    bsp_ord = bsp_front_to_back_order(tree, pv["cam_pos_np"])
                    bsp_rk_np = np.zeros(M, dtype=np.int32)
                    for rk, sid_i in enumerate(bsp_ord):
                        bsp_rk_np[sid_i] = rk
                    bsp_rk = torch.from_numpy(bsp_rk_np).cuda()
                if mode == "patch_only":
                    own = static_grid_owners(pv["th_n"], pv["tw"], N)
                else:
                    raw_cnt = pv["tcounts"].cpu().numpy().astype(np.float64)
                    own = hybrid_2d_base_partition(np.maximum(raw_cnt.reshape(pv["th_n"], pv["tw"]), 1.0), N)
                r = run_multistage_config(
                    ext=ext, cfg_single=cfg1, cfg_multi=cfgN,
                    H=pv["H"], W=pv["W"], tw=pv["tw"], th_n=pv["th_n"], ntiles=pv["ntiles"],
                    means2d=pv["m2d"], conics=pv["con"], colors=pv["col"],
                    opacities=opacities.contiguous(), depths=pv["dep"],
                    fid=fid_use, itiles=itiles_use, g_shard=g_sh, shard_to_node=s2n_g, bsp_rank=bsp_rk,
                    own_base_np=own, t_fe_1gpu=pv["t_fe"], fe_ratio=fe_r,
                    M=M, num_stages=W, selection_mode=mode, use_interval_split=(mode == "amortized"),
                    async_pipeline=async_p, enable_skip=skip, enable_offload=off,
                    patch_first=True, offload_frac=offload_frac, beta=beta, gamma=gamma,
                    retinags_ray_clip=rc_dict,
                )
                rows.append({
                    "k1_ms": r["k1"]["total_ms"],
                    "kN_ms": r["kN"]["total_ms"],
                    "mb": r["total_bytes_mb"],
                    "fb_pct": r["fallback_pct"],
                    "be_stall_pct": r["be_stall_pct"],
                    "pb_stall_pct": r["pb_stall_pct"],
                    "be_ratio": r["be_straggler_ratio"],
                })
            k1_arr = np.array([x["k1_ms"] for x in rows], dtype=np.float64)
            return {
                "num_views": len(rows),
                "k1_med_ms": float(np.median(k1_arr)),
                "k1_p95_ms": float(np.percentile(k1_arr, 95)),
                "k1_p99_ms": float(np.percentile(k1_arr, 99)),
                "k1_max_ms": float(np.max(k1_arr)),
                "slo_60fps_pct": float(np.mean(k1_arr <= 16.6667) * 100.0),
                "kN_med_ms": float(np.median([x["kN_ms"] for x in rows])),
                "kN_p99_ms": float(np.percentile([x["kN_ms"] for x in rows], 99)),
                "mb_mean": float(np.mean([x["mb"] for x in rows])),
                "fb_pct": float(np.mean([x["fb_pct"] for x in rows])),
                "be_stall_pct": float(np.mean([x["be_stall_pct"] for x in rows])),
                "pb_stall_pct": float(np.mean([x["pb_stall_pct"] for x in rows])),
                "be_ratio": float(np.mean([x["be_ratio"] for x in rows])),
            }

        # Explicit warmup of FlowGS CUDA kernels before recording any timing
        _ = eval_setting(proj_list=[proj_1080[0]])
        torch.cuda.synchronize()

        # 1) M sensitivity
        out["sens_M"][scene] = {}
        for M_val in [16, 64, 128, 256, 512]:
            out["sens_M"][scene][str(M_val)] = eval_setting(M=M_val)
            print(f"  [M={M_val:3d}] k1={out['sens_M'][scene][str(M_val)]['k1_med_ms']:.2f}ms kN={out['sens_M'][scene][str(M_val)]['kN_med_ms']:.2f}ms MB={out['sens_M'][scene][str(M_val)]['mb_mean']:.1f} fb={out['sens_M'][scene][str(M_val)]['fb_pct']:.1f}%", flush=True)

        # 2) W sensitivity
        out["sens_W"][scene] = {}
        for W_val in [1, 2, 3, 4, 6]:
            out["sens_W"][scene][str(W_val)] = eval_setting(W=W_val, async_p=(W_val > 1), skip=(W_val > 1), off=(W_val > 1))
            print(f"  [W={W_val:2d}]  k1={out['sens_W'][scene][str(W_val)]['k1_med_ms']:.2f}ms kN={out['sens_W'][scene][str(W_val)]['kN_med_ms']:.2f}ms MB={out['sens_W'][scene][str(W_val)]['mb_mean']:.1f}", flush=True)

        # 3) Offload budget sensitivity (evaluated across ALL official test views for exact P95/SLO parity!)
        out["sens_offload"][scene] = {}
        for f_val in [0.0, 0.02, 0.05, 0.10, 0.20]:
            out["sens_offload"][scene][f"{f_val:.2f}"] = eval_setting(offload_frac=f_val, off=(f_val > 0), proj_list=proj_all_1080)
            print(f"  [Off={f_val:4.2f}] k1={out['sens_offload'][scene][f'{f_val:.2f}']['k1_med_ms']:.2f}ms p95={out['sens_offload'][scene][f'{f_val:.2f}']['k1_p95_ms']:.2f}ms stall={out['sens_offload'][scene][f'{f_val:.2f}']['be_stall_pct']:.1f}% MB={out['sens_offload'][scene][f'{f_val:.2f}']['mb_mean']:.1f}", flush=True)

        # 4) Beta sensitivity
        out["sens_beta"][scene] = {}
        for b_val in [0.0, 0.15, 0.25, 0.40, 0.60]:
            out["sens_beta"][scene][f"{b_val:.2f}"] = eval_setting(beta=b_val)

        # 5) Cluster Strong Scaling N in {4, 8, 16, 32} (FlowGS vs Grendel-GS [uniform] vs RetinaGS)
        out["scale_N"][scene] = {}
        for N_val in [4, 8, 16, 32]:
            out["scale_N"][scene][str(N_val)] = {
                "flowgs": eval_setting(N=N_val, M=max(128, N_val * 8)),
                "grendel": eval_setting(N=N_val, M=N_val, W=1, mode="splat_only", async_p=False, skip=False, off=False, uniform_shards=True),
                "retinags": eval_setting(N=N_val, M=N_val, W=1, mode="patch_only", async_p=False, skip=False, off=False),
            }
            print(f"  [N={N_val:2d}]  FlowGS_k1={out['scale_N'][scene][str(N_val)]['flowgs']['k1_med_ms']:.2f}ms | Grendel_k1={out['scale_N'][scene][str(N_val)]['grendel']['k1_med_ms']:.2f}ms", flush=True)

        # 6) Bandwidth scaling bw in {5, 10, 25, 40} GbE
        out["scale_bw"][scene] = {}
        for bw_val in [5.0, 10.0, 25.0, 40.0]:
            out["scale_bw"][scene][str(int(bw_val))] = {
                "flowgs": eval_setting(bw=bw_val),
                "grendel": eval_setting(M=16, W=1, bw=bw_val, mode="splat_only", async_p=False, skip=False, off=False, uniform_shards=True),
                "retinags": eval_setting(M=16, W=1, bw=bw_val, mode="patch_only", async_p=False, skip=False, off=False),
            }

        # 7) Resolution scaling target_w in {1280, 1920, 2560, 3840}
        out["scale_res"][scene] = {}
        for tw_val in [1280, 1920, 2560, 3840]:
            pv_res = proj_1080 if tw_val == 1920 else [project_view(means, quats, scales, sh, sh_deg, cam, tw_val) for cam, _ in views]
            out["scale_res"][scene][str(tw_val)] = {
                "flowgs": eval_setting(proj_list=pv_res),
                "grendel": eval_setting(M=16, W=1, mode="splat_only", proj_list=pv_res, async_p=False, skip=False, off=False, uniform_shards=True),
                "retinags": eval_setting(M=16, W=1, mode="patch_only", proj_list=pv_res, async_p=False, skip=False, off=False),
            }
            print(f"  [Res={tw_val}] FlowGS_k1={out['scale_res'][scene][str(tw_val)]['flowgs']['k1_med_ms']:.2f}ms | Grendel_k1={out['scale_res'][scene][str(tw_val)]['grendel']['k1_med_ms']:.2f}ms", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved sensitivity & scalability results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
