#!/usr/bin/env python3
"""
FlowGS Scene-Scale (Gaussian Count) Scaling Benchmark on Jetson AGX Orin 64GB.

Constructs 1x, 2x, 4x, 8x densified 3DGS scenes (up to 49.1M Gaussians / 11.6 GB FP32
on Bicycle) using spatially-contiguous Kerbl et al. 3DGS densification split:
  - scale' = scale / k^(1/3)
  - means' = means + N(0, 0.5 * scale)
  - opacity preserved (physical surface opacity intact), stored contiguously per primitive
Evaluates FlowGS vs. Grendel-GS vs. RetinaGS on 16-node 10GbE Jetson AGX Orin 64GB.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from csrc.build_ext import load_flowgs_ext
from flowgs.io_utils import load_ply, load_test_views
from flowgs.kd_partition import build_kdtree_microshards, bsp_front_to_back_order, build_retinags_boundary_membership
from flowgs.stage_pipeline import expand_retinags_intersections
from flowgs.transmittance_sched import hybrid_2d_base_partition, static_grid_owners
from flowgs.cluster_model import ClusterLinkConfig, stall_and_ratio
from benchmarks.run_e2e_and_ablation import run_multistage_config
from benchmarks.run_sens_and_scale import project_view


def densify_scene(means, quats, scales, opacities, sh, factor: int, seed: int = 42):
    """Spatially contiguous k-way 3DGS densification split preserving physical opacity."""
    if factor == 1:
        return means, quats, scales, opacities, sh
    g = torch.Generator(device=means.device)
    g.manual_seed(seed + factor)
    inv_cbrt = 1.0 / (float(factor) ** (1.0 / 3.0))
    new_scales = scales * inv_cbrt
    m_reps = [means]
    for _ in range(1, factor):
        jitter = torch.randn(means.shape, generator=g, device=means.device, dtype=means.dtype) * (0.5 * scales)
        m_reps.append(means + jitter)
    m = torch.stack(m_reps, dim=1).reshape(-1, 3).contiguous()
    q = quats.unsqueeze(1).expand(-1, factor, -1).reshape(-1, 4).contiguous()
    s = new_scales.unsqueeze(1).expand(-1, factor, -1).reshape(-1, 3).contiguous()
    o = opacities.unsqueeze(1).expand(-1, factor).reshape(-1).contiguous()
    sh_out = sh.unsqueeze(1).expand(-1, factor, -1, -1).reshape(-1, sh.shape[1], sh.shape[2]).contiguous()
    return m, q, s, o, sh_out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default=os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    p.add_argument("--scenes", nargs="+", default=["bicycle", "garden", "drjohnson"])
    p.add_argument("--factors", nargs="+", type=int, default=[1, 2, 4, 8])
    p.add_argument("--num_views", type=int, default=6)
    p.add_argument("--calib_json", default="results/multinode_net_calib.json")
    p.add_argument("--out", default="results/scale_gauss.json")
    args = p.parse_args()

    ext = load_flowgs_ext()
    link_eff = 0.865
    rtt_alpha_us = 50.0
    if Path(args.calib_json).exists():
        cal = json.loads(Path(args.calib_json).read_text())
        eff_1m = [r["eff_gbps"] for r in cal.get("measured_records", []) if r["bytes"] >= 1048576]
        if eff_1m:
            link_eff = float(np.clip(max(eff_1m), 0.80, 0.95))

    N = 16
    cfg1 = ClusterLinkConfig(num_nodes=N, bw_gbps=10.0, link_eff=link_eff, rtt_alpha_us=rtt_alpha_us, concurrent_views=1)
    cfgN = ClusterLinkConfig(num_nodes=N, bw_gbps=10.0, link_eff=link_eff, rtt_alpha_us=rtt_alpha_us, concurrent_views=N)

    data_root = Path(args.data_root)
    out = {"config": vars(args), "scale_gauss": {}}

    with torch.no_grad():
        for scene in args.scenes:
            sdir = data_root / scene
            base_m, base_q, base_s, base_o, base_sh = load_ply(str(sdir / "point_cloud.ply"))
            sh_deg = int(round(math.sqrt(base_sh.shape[1]))) - 1
            views_all = load_test_views(sdir, max_views=None)
            idxs = np.linspace(0, len(views_all) - 1, min(args.num_views, len(views_all)), dtype=int)
            views = [views_all[i] for i in idxs]
            out["scale_gauss"][scene] = {}
            print(f"\n=== Gaussian-Count Scaling: {scene} (base={base_m.shape[0]/1e6:.2f}M, {len(views)} views) ===", flush=True)

            # Warmup Orin GPU clocks cleanly before 1x
            for _ in range(3):
                _ = project_view(base_m, base_q, base_s, base_sh, sh_deg, views[0][0], 1920)
            torch.cuda.synchronize()

            for fac in args.factors:
                m, q, s, o, sh = densify_scene(base_m, base_q, base_s, base_o, base_sh, fac)
                n_gauss = int(m.shape[0])
                means_np = m.cpu().numpy()

                s128_np, tree128, s2n128_np, _ = build_kdtree_microshards(means_np, M=128, N=N)
                s16_np, tree16, s2n16_np, _ = build_kdtree_microshards(means_np, M=16, N=N)
                scales_np = s.cpu().numpy()
                aabbs16_np, g_off16_np, g_sh16_np, _ = build_retinags_boundary_membership(
                    means_np, scales_np, tree16, M=16, sigma_mult=3.33,
                )
                del scales_np
                rng_u = np.random.default_rng(42)
                s_unif_np = (rng_u.permutation(n_gauss) % N).astype(np.int32)
                del means_np
                s128_g = torch.from_numpy(s128_np).cuda()
                s2n128_g = torch.from_numpy(s2n128_np).cuda()
                s16_g = torch.from_numpy(s16_np).cuda()
                s2n16_g = torch.from_numpy(s2n16_np).cuda()
                aabbs16_g = torch.from_numpy(aabbs16_np).cuda()
                g_off16_g = torch.from_numpy(g_off16_np).cuda()
                g_sh16_g = torch.from_numpy(g_sh16_np).cuda()
                s_unif_g = torch.from_numpy(s_unif_np).cuda()
                s2n_unif_g = torch.arange(N, dtype=torch.long, device="cuda")

                for _ in range(2):
                    _ = project_view(m, q, s, sh, sh_deg, views[0][0], 1920)
                torch.cuda.synchronize()

                res_by_m = {"flowgs": [], "grendel": [], "retinags": []}
                for cam, _ in views:
                    _ = project_view(m, q, s, sh, sh_deg, cam, 1920)
                    pv = project_view(m, q, s, sh, sh_deg, cam, 1920)
                    raw_cnt = pv["tcounts"].cpu().numpy().astype(np.float64)
                    own_2d = hybrid_2d_base_partition(np.maximum(raw_cnt.reshape(pv["th_n"], pv["tw"]), 1.0), N)
                    own_st = static_grid_owners(pv["th_n"], pv["tw"], N)

                    for m_name, M_val, s_ids_g, s2n_g, tree, own_np, mode, W_val, ap, sk, of in [
                        ("flowgs",   128, s128_g,   s2n128_g,   tree128, own_2d, "amortized",  4, True,  True,  True),
                        ("grendel",   16, s_unif_g, s2n_unif_g, None,    own_2d, "splat_only", 1, False, False, False),
                        ("retinags",  16, s16_g,    s2n16_g,    tree16,  own_st, "patch_only", 1, False, False, False),
                    ]:
                        if m_name == "retinags":
                            fid_use, itiles_use, g_sh = expand_retinags_intersections(pv["fid"], pv["itiles"], g_off16_g, g_sh16_g)
                            vis_ids = torch.where(pv["vmask"])[0]
                            _, _, vis_sh = expand_retinags_intersections(vis_ids, torch.zeros_like(vis_ids), g_off16_g, g_sh16_g)
                            fe_cnt = torch.bincount(s2n_g[vis_sh], minlength=N).cpu().numpy().astype(np.float64)
                            fe_r = float(np.max(fe_cnt) / max(1.0, float(vis_ids.numel()) / N))
                            rc_dict = {"shard_aabbs": aabbs16_g, "cam_params": pv["cam_params"]}
                        else:
                            fid_use, itiles_use = pv["fid"], pv["itiles"]
                            g_sh = s_ids_g[pv["fid"].long()].long()
                            fe_cnt = torch.bincount(s2n_g[s_ids_g[pv["vmask"]].long()], minlength=N).cpu().numpy().astype(np.float64)
                            _, fe_r = stall_and_ratio(fe_cnt)
                            rc_dict = None
                        if tree is None:
                            bsp_rk = torch.arange(M_val, dtype=torch.int32, device="cuda")
                        else:
                            bsp_ord = bsp_front_to_back_order(tree, pv["cam_pos_np"])
                            bsp_rk_np = np.zeros(M_val, dtype=np.int32)
                            for rk, sid_i in enumerate(bsp_ord):
                                bsp_rk_np[sid_i] = rk
                            bsp_rk = torch.from_numpy(bsp_rk_np).cuda()
                        r = run_multistage_config(
                            ext=ext, cfg_single=cfg1, cfg_multi=cfgN,
                            H=pv["H"], W=pv["W"], tw=pv["tw"], th_n=pv["th_n"], ntiles=pv["ntiles"],
                            means2d=pv["m2d"], conics=pv["con"], colors=pv["col"],
                            opacities=o.contiguous(), depths=pv["dep"],
                            fid=fid_use, itiles=itiles_use, g_shard=g_sh, shard_to_node=s2n_g, bsp_rank=bsp_rk,
                            own_base_np=own_np, t_fe_1gpu=pv["t_fe"], fe_ratio=fe_r,
                            M=M_val, num_stages=W_val, selection_mode=mode, use_interval_split=(mode == "amortized"),
                            async_pipeline=ap, enable_skip=sk, enable_offload=of,
                            patch_first=True, offload_frac=0.05, beta=0.25, gamma=20.0,
                            retinags_ray_clip=rc_dict,
                        )
                        res_by_m[m_name].append({
                            "k1_ms": r["k1"]["total_ms"],
                            "fe_ms": r["k1"]["fe_ms"],
                            "comm_ms": r["k1"]["comm_ms"],
                            "pb_ms": r["k1"]["pb_ms"],
                            "be_ms": r["k1"]["be_compute_ms"],
                            "mb": r["total_bytes_mb"],
                        })
                    del pv
                    torch.cuda.empty_cache()

                entry = {"n_gauss": n_gauss, "fp32_gb": round(n_gauss * 236.0 / 1e9, 2)}
                for m_name, rows in res_by_m.items():
                    entry[m_name] = {
                        "k1_med_ms": float(np.median([x["k1_ms"] for x in rows])),
                        "k1_p95_ms": float(np.percentile([x["k1_ms"] for x in rows], 95)),
                        "fe_ms": float(np.mean([x["fe_ms"] for x in rows])),
                        "comm_ms": float(np.mean([x["comm_ms"] for x in rows])),
                        "pb_ms": float(np.mean([x["pb_ms"] for x in rows])),
                        "mb_mean": float(np.mean([x["mb"] for x in rows])),
                    }
                out["scale_gauss"][scene][f"{fac}x"] = entry
                print(
                    f"  [{fac}x | {n_gauss/1e6:5.2f}M ({entry['fp32_gb']:5.2f} GB)] "
                    f"FlowGS={entry['flowgs']['k1_med_ms']:6.2f}ms ({entry['flowgs']['mb_mean']:5.1f}MB) | "
                    f"Grendel={entry['grendel']['k1_med_ms']:6.2f}ms ({entry['grendel']['mb_mean']:5.1f}MB) | "
                    f"Retina={entry['retinags']['k1_med_ms']:6.2f}ms ({entry['retinags']['mb_mean']:5.1f}MB)",
                    flush=True,
                )

                if fac > 1:
                    del m, q, s, o, sh
                del s128_g, s2n128_g, s16_g, s2n16_g, s_unif_g, s2n_unif_g
                gc.collect()
                torch.cuda.empty_cache()

            del base_m, base_q, base_s, base_o, base_sh
            gc.collect()
            torch.cuda.empty_cache()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved Gaussian-count scaling results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
