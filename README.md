# FlowGS

**FlowGS** is a depth-staged heterogeneous dataflow rendering system for distributed 3D Gaussian Splatting (3DGS) on homogeneous 10GbE edge GPU clusters. Centered on offline interleaved KD-Tree micro-sharding and ordered depth stages, FlowGS co-designs **Adaptive Hybrid Dataflow** and **Transmittance-Aware Dynamic Scheduling** to eliminate fixed-granularity wire redundancy and early-termination synchronization stalls while preserving FP32-level rendering fidelity.

---

## Architecture & Repository Layout

```text
FlowGS/
├── csrc/
│   ├── hybrid_compositor.cu       # Custom CUDA kernels: FP16 pre-blend, 1-bit dedup unified rasterizer, associative merge
│   └── build_ext.py               # JIT CUDA C++ extension builder
├── flowgs/
│   ├── io_utils.py                # PLY & test-view loaders, PSNR / SSIM / VGG-LPIPS metrics
│   ├── kd_partition.py            # Offline balanced 3D KD-Tree, subtree interleaving, O(M) visibility order
│   ├── amortized_selector.py      # Cross-tile amortized byte-cost model & narrow-interval exact fallback
│   ├── stage_pipeline.py          # Equal-work prefix-sum depth staging & unified hybrid rasterizer driver
│   ├── transmittance_sched.py     # Hybrid 2D base partition, Stage-0 hardware T_max model, Patch-First offload
│   └── cluster_model.py           # Calibrated multi-node 3-stage asynchronous pipeline timing model
├── benchmarks/
│   ├── calib_multinode_net.py     # Live LAN Jetson multi-board 2 KB patch transfer & associative merge verification
│   ├── run_e2e_and_ablation.py    # 6-scene 138-view E2E performance, quality, breakdown, ablation & mechanism analysis
│   ├── run_sens_and_scale.py      # Strong scaling (4-32 nodes), bandwidth (5-40 GbE), resolution (HD-4K) & sensitivity
│   ├── run_scale_gauss.py         # 1x-8x Gaussian-count scaling (up to 49.1M Gaussians / 11.58 GB FP32)
│   ├── run_overhead_scaling.py    # Memory, runtime sync+merge, and offline KD-Tree asymptotic overhead benchmarks
│   ├── export_golden_csvs.py      # Export paper Figs. 9-13 CSV datasets
│   └── export_sens_scale_csvs.py  # Export paper Figs. 14-19 CSV datasets
├── scripts/
│   ├── kick_the_tires.sh          # Fast (~3 min) smoke test (Bicycle, 4 views)
│   └── reproduce_all.sh           # Full 6-scene 138-view reproduction suite
├── results/                       # Pre-recorded real Jetson AGX Orin 64GB JSON & CSV evaluation artifacts
├── Makefile
├── requirements.txt
└── LICENSE
```

## Hardware & Software Requirements

- **Edge GPU Platform**: NVIDIA Jetson AGX Orin 64GB (MAXN mode, locked 1.30 GHz GPU clock)
- **Software Stack**: CUDA 12/13, PyTorch >= 2.4, `gsplat==1.5.3`, Python 3.10+
- **Datasets**: Standard 30k-iteration pretrained 3DGS checkpoints (`bicycle`, `garden`, `stump`, `treehill`, `flowers`, `drjohnson` from Mip-NeRF 360 and Deep Blending) placed under `$FLOWGS_DATA_ROOT/<scene>/` with `point_cloud.ply`, `cameras.json`, and `gt/`.

## Quick Start

```bash
# 1. Install Python dependencies and build the custom CUDA C++ extension
pip install -r requirements.txt
make build

# 2. Fast artifact smoke test (~3 min on Jetson AGX Orin 64GB)
make kick-the-tires DATA_ROOT=/path/to/3dgs_scenes

# 3. Full 6-scene (138 views) evaluation, scaling, sensitivity, and overhead reproduction
make reproduce DATA_ROOT=/path/to/3dgs_scenes
make scale-gauss DATA_ROOT=/path/to/3dgs_scenes
make overhead DATA_ROOT=/path/to/3dgs_scenes

# 4. Export all figure CSV tables from recorded JSON artifacts
make export-csv
```

## Multi-Node LAN Verification

On the peer receiver node:
```bash
python3 benchmarks/calib_multinode_net.py --role server --port 29580
```
On the donor sender node:
```bash
python3 benchmarks/calib_multinode_net.py --role client --host <PEER_IP> --port 29580
```
Verifies cross-board 2 KB FP16 patch transfer and CUDA associative merging (`max RGB error = 1.19e-7`, `transmittance error = 0.0`) and measures effective Ethernet utilization (`86.5%` at 1 MB payload).

## License

Released under the MIT License (see `LICENSE`).
