# FlowGS

**FlowGS** is a depth-staged heterogeneous dataflow rendering system for distributed 3D Gaussian Splatting (3DGS) on homogeneous 10GbE edge GPU clusters. Centered on offline interleaved KD-Tree micro-sharding and strict view-depth quantile stages, FlowGS co-designs **Adaptive Hybrid Dataflow** and **Transmittance-Aware Dynamic Scheduling** to eliminate fixed-granularity wire redundancy and early-termination synchronization stalls while preserving near-FP32 rendering fidelity.

---

## Architecture & Repository Layout

```text
FlowGS/
├── csrc/
│   ├── hybrid_compositor.cu       # Custom CUDA kernels on hardware CUDA streams: FP16/FP32 pre-blend, RetinaGS ray-indicator kernel, 1-bit dedup unified rasterizer, associative merge
│   └── build_ext.py               # JIT CUDA C++ extension builder (auto-detects target GPU compute capability)
├── flowgs/
│   ├── io_utils.py                # PLY & test-view loaders, PSNR / SSIM / VGG-LPIPS metrics
│   ├── kd_partition.py            # Offline balanced 3D KD-Tree, subtree interleaving, O(M) visibility order & RetinaGS boundary AABBs
│   ├── amortized_selector.py      # Cross-tile amortized byte-cost heuristic & narrow-interval exact fallback
│   ├── stage_pipeline.py          # View-depth quantile stage runner & RetinaGS intersection expansion
│   └── transmittance_sched.py     # Hybrid 2D base partition, Stage-0 hardware T_max model, Patch-First offload
├── benchmarks/
│   ├── run_cluster_distributed.py # Core N-node (4-32 node) torchrun async distributed runtime (dual CUDA streams, pinned ring buffers, non-blocking All-to-All & hidden Stage-0 sync)
│   ├── run_e2e_and_ablation.py    # 16-node 6-scene 138-view E2E performance, quality, breakdown & decoupled ablation driver
│   ├── run_sens_and_scale.py      # Multi-node sensitivity (M, W, offload, beta) & resolution/cluster/bandwidth scaling driver
│   ├── run_scale_gauss.py         # Multi-node 1x-8x Gaussian density stress test (up to 49.1M Gaussians / 11.58 GB FP32)
│   ├── run_overhead_scaling.py    # Multi-node HBM footprint, live Ethernet sync+merge, and offline KD-Tree build profiler
│   ├── verify_lan_merge.py        # Pairwise Ethernet LAN 2 KB FP16 patch transfer & CUDA associative merge verifier
│   ├── export_golden_csvs.py      # Export paper E2E, quality, breakdown, ablation & mechanism CSV datasets
│   └── export_sens_scale_csvs.py  # Export paper scalability & sensitivity CSV datasets
├── scripts/
│   ├── kick_the_tires.sh          # Fast (~3 min) kernel parity suite + live 2-rank torchrun smoke test on 1 AGX Orin
│   ├── run_cluster_16node.sh      # 16-node Jetson AGX Orin 64GB torchrun cluster launcher
│   ├── shape_bandwidth.sh         # Linux tc token-bucket Ethernet rate shaping helper (e.g., 5 GbE sweep)
│   └── reproduce_all.sh           # Full 16-node (or 4-32 node) cluster reproduction & CSV export pipeline
├── tests/
│   └── test_kernel_parity.py      # Differential parity vs. gsplat 1.5.3, merge exactness, global quantile & offload test
├── results/                       # Output directory populated at runtime by evaluators (no pre-baked logs committed)
├── Makefile
├── requirements.txt
└── LICENSE
```

## Hardware & Software Requirements

- **Primary Evaluation Cluster**: Homogeneous 16-node (scaling from 4 to 32 nodes) NVIDIA Jetson AGX Orin 64GB cluster (`MAXN` mode pinned at 1.30 GHz via `nvpmodel -m 0 && jetson_clocks`) interconnected over switched 10GbE Ethernet (using Linux `tc` shaping for 5 GbE and higher-speed switch ports for 25–40 GbE).
- **Portable Arbitrary-$N$ Deployment**: FlowGS's JIT CUDA builder (`csrc/build_ext.py`), arbitrary-$N$ KD-Tree/2D partitioners, and `torchrun` Gloo runtime (`benchmarks/run_cluster_distributed.py`) run across any cluster size $N \ge 2$ and homogeneous or heterogeneous CUDA hosts.
- **Software Stack**: Ubuntu 24.04.5 LTS, CUDA 12/13, PyTorch >= 2.4 (`torch.distributed` / `torchrun`), `gsplat==1.5.3`, Python 3.10+.
- **Datasets**: Official 30,000-iteration FP32 3DGS checkpoints (`bicycle`, `garden`, `stump`, `treehill`, `flowers`, `drjohnson` from Mip-NeRF 360 and Deep Blending) placed under `$FLOWGS_DATA_ROOT/<scene>/` with `point_cloud.ply`, `cameras.json`, and `gt/`.

## Quick Start & Artifact Reproduction

```bash
# 1. Lock clocks on each Jetson AGX Orin node, install dependencies, and compile CUDA kernels
sudo nvpmodel -m 0 && sudo jetson_clocks
export FLOWGS_DATA_ROOT=/path/to/3dgs_scenes
pip install -r requirements.txt
make build

# 2. Fast kick-the-tires distributed smoke verification on 1 Jetson AGX Orin node (2-rank torchrun)
make kick-the-tires DATA_ROOT=$FLOWGS_DATA_ROOT

# 3. Full 16-node Jetson AGX Orin 10GbE cluster execution (launch identically on each rank r in 0..15)
NNODES=16 NODE_RANK=<r> MASTER_ADDR=<RANK0_IP> make cluster-run DATA_ROOT=$FLOWGS_DATA_ROOT

# 4. Full 16-node paper reproduction suite (E2E, ablation, sensitivity, HD-4K, 1x-8x density, overheads & CSVs)
NNODES=16 NODE_RANK=<r> MASTER_ADDR=<RANK0_IP> make reproduce DATA_ROOT=$FLOWGS_DATA_ROOT
```

To sweep cluster strong scaling across $N \in \{4, 8, 16, 32\}$, pass `NNODES=4|8|16|32` to `make cluster-run` or `make overhead`. For pairwise Ethernet LAN 2 KB FP16 patch transfer and CUDA associative merge verification:
```bash
# Receiver node:
python3 benchmarks/verify_lan_merge.py --role server --port 29580
# Sender node:
python3 benchmarks/verify_lan_merge.py --role client --host <PEER_IP> --port 29580
```

## License

Released under the MIT License (see `LICENSE`).
