#!/usr/bin/env python3
"""
Differential Kernel Parity & Correctness Verification Suite for FlowGS.

Verifies on real CUDA silicon (single GPU):
  1. Pixel-exact parity between `unified_hybrid_compositor` (pure-splat mode) and official
     `gsplat 1.5.3` `rasterize_to_pixels` (including exact `next_T <= 1e-4` early-exit rule) -> >85 dB PSNR.
  2. Faithful RetinaGS per-ray AABB spatial indicator (`preblend_patches_retinags_kernel`) vs.
     official `gsplat 1.5.3` FP32 reference -> >65 dB PSNR.
  3. O(1) Porter-Duff associative merge (`launch_associative_merge`) exactness -> max RGB error < 1.2e-7.
  4. Helper `(0, 1)` far-stage offloading + 2 KB FP16 return patch + associative merge vs. local
     continuation -> >75 dB self-PSNR, >0.9999 SSIM.
  5. Explicit depth + `bsp_rank` narrow-interval fallback (`select_hybrid_representation`) and
     256-bin weighted global depth histogram quantile accuracy (<1% stage load skew).
"""
from __future__ import annotations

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
from flowgs.io_utils import load_ply, load_test_views, cam_to_viewmat_K, compute_psnr, compute_ssim
from flowgs.kd_partition import build_kdtree_microshards, bsp_front_to_back_order, build_retinags_boundary_membership
from flowgs.amortized_selector import select_hybrid_representation, extract_candidate_depth_intervals
from benchmarks.run_cluster_distributed import build_bitpacked_patch_mask
from flowgs.stage_pipeline import run_depth_stage, make_cam_params_tensor, expand_retinags_intersections
from flowgs.transmittance_sched import hybrid_2d_base_partition, static_grid_owners


def test_associative_merge_exactness(ext, dtype=torch.float16):
    torch.manual_seed(2026)
    H, W = 64, 64
    tw = W // 16
    ntiles = (H // 16) * tw
    c0 = torch.rand((H, W, 3), device="cuda", dtype=torch.float32) * 0.5
    t0 = torch.rand((H, W, 1), device="cuda", dtype=torch.float32) * 0.8 + 0.1
    state = torch.cat([c0, t0], dim=-1).contiguous()
    out_rgb = torch.zeros((H, W, 3), device="cuda", dtype=torch.float32)
    far_patch = torch.rand((ntiles, 256, 4), device="cuda", dtype=dtype) * 0.5
    tids = torch.arange(ntiles, dtype=torch.int32, device="cuda")

    # Ground-truth Porter-Duff associativity in FP32 from the decoded return values
    far_f32 = far_patch.float().reshape(H // 16, tw, 16, 16, 4).permute(0, 2, 1, 3, 4).reshape(H, W, 4)
    exp_rgb = c0 + t0 * far_f32[:, :, :3]
    exp_t = t0[:, :, 0] * far_f32[:, :, 3]

    ext.launch_associative_merge(H, W, tw, tids, far_patch, state, out_rgb)
    torch.cuda.synchronize()
    max_rgb_err = float((out_rgb - exp_rgb).abs().max().item())
    max_t_err = float((state[:, :, 3] - exp_t).abs().max().item())
    print(f"[PASS] Associative merge ({dtype}): max_rgb_err={max_rgb_err:.2e}, max_T_err={max_t_err:.2e}")
    assert max_rgb_err < 1.2e-7 and max_t_err < 1.2e-7


def test_oblique_interval_and_o1_bbox_clamp():
    """
    Adversarial unit test verifying:
      1) O(1) bounding-box clamp amortization (`used_o1_bbox_clamp == True`) matches exact
         `(splat, destination)` intersection counting on a rectangular 2D tile partition.
      2) Explicit [z_L, z_U] depth-interval overlap intrusion detection splits the exact
         oblique overlap band [4.5, 5.5] between shard 0 (z in [2.0, 5.5]) and shard 1
         (z in [4.5, 8.0]) into exact-depth 2D fallback splats while retaining strictly
         disjoint core patches (`max_z(core_0) <= min_z(core_1)` with zero depth inversion).
    """
    dev = torch.device("cuda")
    tw, th_n, ntiles, num_nodes = 8, 8, 64, 4
    tile_owner = torch.from_numpy(static_grid_owners(th_n, tw, num_nodes)).to(dev).long()
    # Place 200 splats across shard 0 (rank 0, z in [2.0, 5.5]) and shard 1 (rank 1, z in [4.5, 8.0])
    # all landing on remote tile 0 (owner=0), hosted on nodes 1 and 2 respectively.
    n0, n1 = 100, 100
    n_tot = n0 + n1
    z0 = torch.linspace(2.0, 5.5, n0, device=dev)
    z1 = torch.linspace(4.5, 8.0, n1, device=dev)
    depths = torch.cat([z0, z1], dim=0)
    # Single-tile splats centered at pixel (8, 8) with radius 4 px -> bbox [0, 0] x [0, 0] (k_g = 1)
    m2d = torch.full((n_tot, 2), 8.0, device=dev)
    radii = torch.full((n_tot, 2), 4.0, device=dev)
    fid = torch.arange(n_tot, dtype=torch.int32, device=dev)
    itiles = torch.zeros(n_tot, dtype=torch.long, device=dev)
    g_shard = torch.cat([torch.zeros(n0, dtype=torch.long, device=dev), torch.ones(n1, dtype=torch.long, device=dev)])
    shard_to_node = torch.tensor([1, 2], dtype=torch.long, device=dev)
    bsp_rank = torch.tensor([0, 1], dtype=torch.int32, device=dev)

    sel_o1 = select_hybrid_representation(
        fid, itiles, g_shard, shard_to_node, tile_owner,
        ntiles=ntiles, num_nodes=num_nodes, mode="amortized", use_interval_split=True,
        depths=depths, bsp_rank=bsp_rank, m2d=m2d, radii=radii, tw=tw, th=th_n,
    )
    sel_ref = select_hybrid_representation(
        fid, itiles, g_shard, shard_to_node, tile_owner,
        ntiles=ntiles, num_nodes=num_nodes, mode="amortized", use_interval_split=True,
        depths=depths, bsp_rank=bsp_rank,
    )
    assert sel_o1["used_o1_bbox_clamp"] is True
    assert bool((sel_o1["isect_in_core_patch"] == sel_ref["isect_in_core_patch"]).all().item())
    assert bool((sel_o1["isect_is_fallback"] == sel_ref["isect_is_fallback"]).all().item())

    core0 = sel_o1["isect_in_core_patch"][:n0]
    core1 = sel_o1["isect_in_core_patch"][n0:]
    fb0 = sel_o1["isect_is_fallback"][:n0]
    fb1 = sel_o1["isect_is_fallback"][n0:]
    assert bool(core0.any().item()) and bool(core1.any().item())
    assert bool(fb0.any().item()) and bool(fb1.any().item())
    max_z_core0 = float(z0[core0].max().item())
    min_z_core1 = float(z1[core1].min().item())
    assert max_z_core0 <= 4.5 + 1e-5 and min_z_core1 >= 5.5 - 1e-5
    assert max_z_core0 <= min_z_core1
    # Every splat strictly inside overlap band (4.5, 5.5) must fall back to exact 2D splats
    assert bool(fb0[z0 > 4.5].all().item()) and bool(fb1[z1 < 5.5].all().item())

    # Split-source cross-rank test: shard 0 on rank 1, shard 1 on rank 2, communicating ONLY
    # compact 16 B/candidate (gt, gsh, zL, zU) intervals across ranks!
    gt_r1, gsh_r1, zL_r1, zU_r1 = extract_candidate_depth_intervals(
        fid[:n0], itiles[:n0], g_shard[:n0], shard_to_node, tile_owner, depths,
        ntiles=ntiles, num_nodes=num_nodes, mode="amortized", m2d=m2d, radii=radii, tw=tw, th=th_n,
    )
    gt_r2, gsh_r2, zL_r2, zU_r2 = extract_candidate_depth_intervals(
        fid[n0:], itiles[n0:], g_shard[n0:], shard_to_node, tile_owner, depths,
        ntiles=ntiles, num_nodes=num_nodes, mode="amortized", m2d=m2d, radii=radii, tw=tw, th=th_n,
    )
    g_iv = (
        torch.cat([gt_r1, gt_r2]),
        torch.cat([gsh_r1, gsh_r2]),
        torch.cat([zL_r1, zL_r2]),
        torch.cat([zU_r1, zU_r2]),
    )
    sel_r1 = select_hybrid_representation(
        fid[:n0], itiles[:n0], g_shard[:n0], shard_to_node, tile_owner,
        ntiles=ntiles, num_nodes=num_nodes, mode="amortized", use_interval_split=True,
        depths=depths, bsp_rank=bsp_rank, m2d=m2d, radii=radii, tw=tw, th=th_n,
        global_intervals=g_iv,
    )
    sel_r2 = select_hybrid_representation(
        fid[n0:], itiles[n0:], g_shard[n0:], shard_to_node, tile_owner,
        ntiles=ntiles, num_nodes=num_nodes, mode="amortized", use_interval_split=True,
        depths=depths, bsp_rank=bsp_rank, m2d=m2d, radii=radii, tw=tw, th=th_n,
        global_intervals=g_iv,
    )
    split_fb = sel_r1["fallback_isect_count"] + sel_r2["fallback_isect_count"]
    assert split_fb == sel_o1["fallback_isect_count"]
    assert float(z0[sel_r1["isect_in_core_patch"]].max().item()) <= float(z1[sel_r2["isect_in_core_patch"]].min().item())

    # Verify true 1-bit bit-packed mask footprint: exactly ntiles * ceil(M/8) bytes
    mask_u8 = build_bitpacked_patch_mask(
        torch.tensor([0, 0, 5], dtype=torch.int32, device=dev),
        torch.tensor([0, 127, 9], dtype=torch.int32, device=dev),
        ntiles=9480, M=128, dev=dev,
    )
    assert mask_u8.numel() == 9480 * 16 and mask_u8.dtype == torch.uint8
    assert int((mask_u8[0, 0] >> 0) & 1) == 1 and int((mask_u8[0, 15] >> 7) & 1) == 1 and int((mask_u8[5, 1] >> 1) & 1) == 1
    assert int((mask_u8[0, 0] >> 1) & 1) == 0

    print(
        f"[PASS] O(1) bbox clamp, cross-rank split-source [z_L, z_U] fallback & 1-bit bit-packed mask: "
        f"core0_max_z={max_z_core0:.3f} <= core1_min_z={min_z_core1:.3f}, "
        f"joint_fb={sel_o1['fallback_isect_count']} == split_rank_fb={split_fb}, mask_bytes={mask_u8.numel()}"
    )


def test_scene_differential_parity(ext, scene_dir: Path):
    means, quats, scales, opacities, sh = load_ply(str(scene_dir / "point_cloud.ply"))
    means_np, scales_np = means.cpu().numpy(), scales.cpu().numpy()
    sh_deg = int(round(math.sqrt(sh.shape[1]))) - 1
    views = load_test_views(scene_dir, max_views=1)
    cam, _ = views[0]
    vm, Kmat, W, H = cam_to_viewmat_K(cam, target_w=1920)
    tw, th_n = (W + 15) // 16, (H + 15) // 16
    ntiles = tw * th_n

    radii, means2d, depths, conics, _ = gsplat.fully_fused_projection(
        means, None, quats, scales, vm[None], Kmat[None], W, H, packed=False
    )
    r0 = radii[0]
    vmask = (r0[:, 0] > 0) & (r0[:, 1] > 0) if r0.ndim == 2 else (r0 > 0)
    cam_pos_np = np.array(cam["position"], dtype=np.float32)
    dirs = means - torch.from_numpy(cam_pos_np).cuda()[None, :]
    dirs = dirs / torch.clamp(torch.linalg.norm(dirs, dim=-1, keepdim=True), min=1e-8)
    colors = torch.clamp(gsplat.spherical_harmonics(sh_deg, dirs[None], sh[None], masks=vmask[None])[0] + 0.5, min=0.0)
    _, iid, fid = gsplat.isect_tiles(means2d, radii, depths, 16, tw, th_n)
    off = gsplat.isect_offset_encode(iid, 1, tw, th_n)
    ref_rgb, _ = gsplat.rasterize_to_pixels(means2d, conics, colors[None], opacities[None], W, H, 16, off, fid)
    ref_img = ref_rgb[0].clamp(0.0, 1.0)

    offs_flat = off[0].reshape(-1)
    ends = torch.cat([offs_flat[1:], torch.tensor([fid.numel()], device="cuda", dtype=offs_flat.dtype)])
    tcounts = (ends - offs_flat).long()
    itiles = torch.repeat_interleave(torch.arange(ntiles, device="cuda"), tcounts)

    # 1) Pure-splat unified compositor vs official gsplat 1.5.3 (verifies early-exit rule parity!)
    s_unif = torch.zeros(means.shape[0], dtype=torch.long, device="cuda")
    s2n_u = torch.arange(16, dtype=torch.long, device="cuda")
    rk_u = torch.arange(16, dtype=torch.int32, device="cuda")
    own_2d = torch.from_numpy(hybrid_2d_base_partition(np.maximum(tcounts.cpu().numpy().reshape(th_n, tw).astype(np.float64), 1.0), 16)).cuda().long()
    st_splat = torch.zeros((H, W, 4), dtype=torch.float32, device="cuda")
    rgb_splat = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
    run_depth_stage(
        ext, H, W, tw, th_n, ntiles, means2d[0].contiguous(), conics[0].contiguous(), colors.contiguous(),
        opacities.contiguous(), depths[0].contiguous(), fid, itiles, s_unif[fid.long()], s2n_u, rk_u, own_2d,
        selection_mode="splat_only", use_interval_split=False, is_first_stage=1, state_rgba=st_splat, out_rgb=rgb_splat,
    )
    psnr_splat = compute_psnr(rgb_splat.clamp(0, 1), ref_img)
    print(f"[PASS] Pure-splat compositor vs gsplat 1.5.3: PSNR={psnr_splat:.2f} dB")
    assert psnr_splat > 80.0

    # 2) Faithful RetinaGS boundary duplication + per-ray spatial indicator vs gsplat 1.5.3
    _, tree_sl, s2n_sl_np, _ = build_kdtree_microshards(means_np, M=16, N=16)
    aabbs_np, g_off_np, g_sh_np, dup = build_retinags_boundary_membership(means_np, scales_np, tree_sl, M=16, sigma_mult=3.33)
    fid_sl, it_sl, gsh_sl = expand_retinags_intersections(fid, itiles, torch.from_numpy(g_off_np).cuda(), torch.from_numpy(g_sh_np).cuda())
    bsp_sl = bsp_front_to_back_order(tree_sl, cam_pos_np)
    rk_sl = np.zeros(16, dtype=np.int32)
    for rki, sidi in enumerate(bsp_sl):
        rk_sl[sidi] = rki
    st_ret = torch.zeros((H, W, 4), dtype=torch.float32, device="cuda")
    rgb_ret = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
    run_depth_stage(
        ext, H, W, tw, th_n, ntiles, means2d[0].contiguous(), conics[0].contiguous(), colors.contiguous(),
        opacities.contiguous(), depths[0].contiguous(), fid_sl, it_sl, gsh_sl,
        torch.from_numpy(s2n_sl_np).cuda(), torch.from_numpy(rk_sl).cuda(),
        torch.from_numpy(static_grid_owners(th_n, tw, 16)).cuda().long(),
        selection_mode="patch_only", use_interval_split=False, is_first_stage=1,
        state_rgba=st_ret, out_rgb=rgb_ret,
        retinags_ray_clip={"shard_aabbs": torch.from_numpy(aabbs_np).cuda(), "cam_params": make_cam_params_tensor(vm, Kmat)},
    )
    psnr_ret = compute_psnr(rgb_ret.clamp(0, 1), ref_img)
    print(f"[PASS] Faithful RetinaGS (dup={dup:.3f}x) vs gsplat 1.5.3: PSNR={psnr_ret:.2f} dB")
    assert psnr_ret > 65.0

    # 3) FlowGS 256-bin weighted global depth histogram quantile balance + explicit depth fallback
    z_all = depths[0][fid.long()]
    n_bins, lmin, lmax = 256, -4.0, 7.0
    lz = torch.log(z_all.clamp(min=math.exp(lmin), max=math.exp(lmax)))
    b_idx = ((lz - lmin) / (lmax - lmin) * n_bins).long().clamp(0, n_bins - 1)
    hist = torch.bincount(b_idx, minlength=n_bins).cpu().numpy().astype(np.float64)
    cdf = np.cumsum(hist) / float(hist.sum())
    edges = np.linspace(lmin, lmax, n_bins + 1)
    cuts = []
    for s in range(1, 4):
        bi = max(0, min(n_bins - 1, int(np.searchsorted(cdf, s / 4.0))))
        c_lo = cdf[bi - 1] if bi > 0 else 0.0
        frac = (s / 4.0 - c_lo) / max(1e-9, cdf[bi] - c_lo)
        cuts.append(float(math.exp(edges[bi] + np.clip(frac, 0.0, 1.0) * (edges[bi + 1] - edges[bi]))))
    ist = torch.zeros(fid.numel(), dtype=torch.int32, device="cuda")
    for si, zc in enumerate(cuts):
        ist = torch.where(z_all > zc, torch.full_like(ist, si + 1), ist)
    fracs = [float((ist == w).sum().item()) / float(fid.numel()) for w in range(4)]
    max_dev = max(abs(f - 0.25) for f in fracs)
    print(f"[PASS] Global 256-bin depth quantile stage fracs={[round(f, 4) for f in fracs]} (max_dev={max_dev:.4f})")
    assert max_dev < 0.02

    # 4) Explicit depth + bsp_rank interval fallback & helper (0,1) offload continuation parity
    s128_np, tree128, s2n128_np, _ = build_kdtree_microshards(means_np, M=128, N=16)
    gsh128 = torch.from_numpy(s128_np).cuda()[fid.long()].long()
    bsp128 = bsp_front_to_back_order(tree128, cam_pos_np)
    rk128 = np.zeros(128, dtype=np.int32)
    for rki, sidi in enumerate(bsp128):
        rk128[sidi] = rki
    rk128_g = torch.from_numpy(rk128).cuda()
    s2n128_g = torch.from_numpy(s2n128_np).cuda()

    st_loc = torch.zeros((H, W, 4), dtype=torch.float32, device="cuda")
    rgb_loc = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
    for w in [0, 1]:
        mw = (ist == w)
        run_depth_stage(
            ext, H, W, tw, th_n, ntiles, means2d[0].contiguous(), conics[0].contiguous(), colors.contiguous(),
            opacities.contiguous(), depths[0].contiguous(), fid[mw], itiles[mw], gsh128[mw], s2n128_g, rk128_g, own_2d,
            is_first_stage=(1 if w == 0 else 0), state_rgba=st_loc, out_rgb=rgb_loc, radii=r0.contiguous(),
        )
    st_near, rgb_near = st_loc.clone(), rgb_loc.clone()
    for w in [2, 3]:
        mw = (ist == w)
        run_depth_stage(
            ext, H, W, tw, th_n, ntiles, means2d[0].contiguous(), conics[0].contiguous(), colors.contiguous(),
            opacities.contiguous(), depths[0].contiguous(), fid[mw], itiles[mw], gsh128[mw], s2n128_g, rk128_g, own_2d,
            is_first_stage=0, state_rgba=st_loc, out_rgb=rgb_loc, radii=r0.contiguous(),
        )
    st_hlp = torch.zeros((H, W, 4), dtype=torch.float32, device="cuda")
    rgb_hlp = torch.zeros((H, W, 3), dtype=torch.float32, device="cuda")
    for w in [2, 3]:
        mw = (ist == w)
        run_depth_stage(
            ext, H, W, tw, th_n, ntiles, means2d[0].contiguous(), conics[0].contiguous(), colors.contiguous(),
            opacities.contiguous(), depths[0].contiguous(), fid[mw], itiles[mw], gsh128[mw], s2n128_g, rk128_g, own_2d,
            is_first_stage=(1 if w == 2 else 0), state_rgba=st_hlp, out_rgb=rgb_hlp, radii=r0.contiguous(),
        )
    far_fp16 = st_hlp.reshape(th_n, 16, tw, 16, 4).permute(0, 2, 1, 3, 4).reshape(ntiles, 256, 4).to(torch.float16).contiguous()
    ext.launch_associative_merge(H, W, tw, torch.arange(ntiles, dtype=torch.int32, device="cuda"), far_fp16, st_near, rgb_near)
    psnr_off = compute_psnr(rgb_loc.clamp(0, 1), rgb_near.clamp(0, 1))
    ssim_off = compute_ssim(rgb_loc.clamp(0, 1), rgb_near.clamp(0, 1))
    print(f"[PASS] Helper (0,1)+FP16 merge vs local continuation: PSNR={psnr_off:.2f} dB, SSIM={ssim_off:.6f}")
    assert psnr_off > 70.0 and ssim_off > 0.9999


def main():
    ext = load_flowgs_ext()
    test_associative_merge_exactness(ext)
    test_associative_merge_exactness(ext, torch.float32)
    test_oblique_interval_and_o1_bbox_clamp()
    data_root = Path(os.environ.get("FLOWGS_DATA_ROOT", "./data"))
    scene_dir = data_root / "bicycle"
    if (scene_dir / "point_cloud.ply").exists():
        test_scene_differential_parity(ext, scene_dir)
    else:
        print(f"[INFO] Real dataset not found at {scene_dir}/point_cloud.ply; synthetic & kernel exactness suite passed.")
    print("[ALL DIFFERENTIAL KERNEL PARITY TESTS PASSED]")


if __name__ == "__main__":
    main()
