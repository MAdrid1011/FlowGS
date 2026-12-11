#!/usr/bin/env python3
"""Measure 3-scene FlowGS overhead scaling (Memory vs N, Ctrl+Merge vs N, KD-Tree Build vs 1x-8x) on AGX Orin."""
from __future__ import annotations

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
from flowgs.io_utils import load_ply, load_test_views
from flowgs.kd_partition import build_kdtree_microshards, bsp_front_to_back_order
from flowgs.transmittance_sched import hybrid_2d_base_partition
from flowgs.cluster_model import ClusterLinkConfig, stall_and_ratio
from benchmarks.run_e2e_and_ablation import run_multistage_config
from benchmarks.run_sens_and_scale import project_view
from benchmarks.run_scale_gauss import densify_scene


def main() -> None:
    ext = load_flowgs_ext()
    data_root = Path(os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    scenes = ["bicycle", "garden", "drjohnson"]
    out = {"mem_N": {}, "ctrl_N": {}, "kd_scale": {}}

    with torch.no_grad():
        for sc in scenes:
            sdir = data_root / sc
            bm, bq, bs, bo, bsh = load_ply(str(sdir / "point_cloud.ply"))
            sh_deg = int(round(math.sqrt(bsh.shape[1]))) - 1
            views_all = load_test_views(sdir, max_views=None)
            idxs = np.linspace(0, len(views_all) - 1, 4, dtype=int)
            views = [views_all[i] for i in idxs]
            total_fp32_bytes = (bm.numel() + bq.numel() + bs.numel() + bo.numel() + bsh.numel()) * 4

            _ = project_view(bm, bq, bs, bsh, sh_deg, views[0][0], 1920)
            pvs = [project_view(bm, bq, bs, bsh, sh_deg, cam, 1920) for cam, _ in views]
            H, W, ntiles = pvs[0]["H"], pvs[0]["W"], pvs[0]["ntiles"]
            state_mb = (H * W * 4 * 4) / 1e6

            out["mem_N"][sc] = {}
            out["ctrl_N"][sc] = {}
            means_np = bm.cpu().numpy()

            for N in [4, 8, 16, 32]:
                M = max(128, 8 * N)
                shard_mb = (total_fp32_bytes / N) / 1e6
                mask_mb = (ntiles * M / 8.0 + ntiles * 2.0) / 1e6
                out["mem_N"][sc][str(N)] = {
                    "shard_mb": round(shard_mb, 3),
                    "state_mb": round(state_mb, 3),
                    "mask_kb": round((ntiles * M / 8.0 + ntiles * 2.0) / 1024.0, 2),
                    "total_mb": round(shard_mb + state_mb + mask_mb, 3),
                }
                s_ids_np, tree, s2n_np, _ = build_kdtree_microshards(means_np, M=M, N=N)
                s_ids_g = torch.from_numpy(s_ids_np).cuda()
                s2n_g = torch.from_numpy(s2n_np).cuda()
                cfg1 = ClusterLinkConfig(num_nodes=N, bw_gbps=10.0, link_eff=0.865, rtt_alpha_us=50.0, concurrent_views=1)
                cfgN = ClusterLinkConfig(num_nodes=N, bw_gbps=10.0, link_eff=0.865, rtt_alpha_us=50.0, concurrent_views=N)
                ctrl_us_list = []
                state_tmp = torch.zeros((H, W, 4), dtype=torch.float32, device="cuda")
                rgb_tmp = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
                for pv in pvs:
                    g_sh = s_ids_g[pv["fid"].long()].long()
                    fe_cnt = torch.bincount(s2n_g[s_ids_g[pv["vmask"]].long()], minlength=N).cpu().numpy().astype(np.float64)
                    _, fe_r = stall_and_ratio(fe_cnt)
                    bsp_ord = bsp_front_to_back_order(tree, pv["cam_pos_np"])
                    bsp_rk_np = np.zeros(M, dtype=np.int32)
                    for rk, sid_i in enumerate(bsp_ord):
                        bsp_rk_np[sid_i] = rk
                    raw_cnt = pv["tcounts"].cpu().numpy().astype(np.float64)
                    own = hybrid_2d_base_partition(np.maximum(raw_cnt.reshape(pv["th_n"], pv["tw"]), 1.0), N)
                    r = run_multistage_config(
                        ext=ext, cfg_single=cfg1, cfg_multi=cfgN,
                        H=pv["H"], W=pv["W"], tw=pv["tw"], th_n=pv["th_n"], ntiles=pv["ntiles"],
                        means2d=pv["m2d"], conics=pv["con"], colors=pv["col"],
                        opacities=bo.contiguous(), depths=pv["dep"],
                        fid=pv["fid"], itiles=pv["itiles"], g_shard=g_sh, shard_to_node=s2n_g,
                        bsp_rank=torch.from_numpy(bsp_rk_np).cuda(),
                        own_base_np=own, t_fe_1gpu=pv["t_fe"], fe_ratio=fe_r,
                        M=M, num_stages=4, selection_mode="amortized", use_interval_split=True,
                        async_pipeline=True, enable_skip=True, enable_offload=True,
                        patch_first=True, offload_frac=0.05, beta=0.25, gamma=20.0,
                    )
                    # Steady-state 20-iteration median CUDA Event timing for actual migrated tiles
                    n_mig = int(r["n_migrated"])
                    sync_us = cfg1.sync_allgather_ms(int(r["sync_bytes"])) * 1000.0
                    if n_mig > 0:
                        mig_ids = torch.arange(n_mig, dtype=torch.int32, device="cuda")
                        dummy = torch.zeros((n_mig, 256, 4), dtype=torch.float16, device="cuda")
                        dummy[:, :, 3] = 1.0
                        for _ in range(5):
                            ext.launch_associative_merge(H, W, pv["tw"], mig_ids, dummy, state_tmp, rgb_tmp)
                        torch.cuda.synchronize()
                        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        mts = []
                        for _ in range(20):
                            ev0.record()
                            ext.launch_associative_merge(H, W, pv["tw"], mig_ids, dummy, state_tmp, rgb_tmp)
                            ev1.record()
                            torch.cuda.synchronize()
                            mts.append(ev0.elapsed_time(ev1) * 1000.0)
                        merge_us = float(np.median(mts))
                    else:
                        merge_us = 0.0
                    ctrl_us_list.append(sync_us + merge_us)
                out["ctrl_N"][sc][str(N)] = round(float(np.mean(ctrl_us_list)), 2)
                del s_ids_g, s2n_g, state_tmp, rgb_tmp

            out["kd_scale"][sc] = {}
            for fac in [1, 2, 4, 6, 8]:
                m, q, s, o, sh = densify_scene(bm, bq, bs, bo, bsh, fac)
                m_np = m.cpu().numpy()
                t0 = time.perf_counter()
                _ = build_kdtree_microshards(m_np, M=128, N=16)
                t_kd = time.perf_counter() - t0
                out["kd_scale"][sc][f"{fac}x"] = {"n_gauss": int(m.shape[0]), "kd_s": round(t_kd, 3)}
                if fac > 1:
                    del m, q, s, o, sh
                del m_np
                gc.collect()
                torch.cuda.empty_cache()

            mem_str = {k: v["total_mb"] for k, v in out["mem_N"][sc].items()}
            kd_str = {k: v["kd_s"] for k, v in out["kd_scale"][sc].items()}
            print(f"[{sc}] mem_N={mem_str} | ctrl_N={out['ctrl_N'][sc]} | kd_scale={kd_str}", flush=True)
            del bm, bq, bs, bo, bsh, pvs, means_np
            gc.collect()
            torch.cuda.empty_cache()

    out_path = REPO / "results/overhead_scaling.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
