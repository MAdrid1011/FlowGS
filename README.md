# FlowGS

**FlowGS** is a depth-staged heterogeneous dataflow rendering system for distributed 3D Gaussian Splatting (3DGS) on homogeneous 10GbE edge GPU clusters. Centered on offline interleaved KD-Tree micro-sharding and strict view-depth quantile stages, FlowGS co-designs **Adaptive Hybrid Dataflow** and **Transmittance-Aware Dynamic Scheduling** to eliminate fixed-granularity wire redundancy and early-termination synchronization stalls while preserving near-FP32 rendering fidelity.

---

## Architecture & Repository Layout

```text
FlowGS/
├── csrc/
│   ├── hybrid_compositor.cu       # Custom CUDA kernels: FP16/FP32 pre-blend, 1-bit dedup unified rasterizer, associative merge
│   └── build_ext.py               # JIT CUDA C++ extension builder
├── flowgs/
│   ├── io_utils.py                # PLY & test-view loaders, PSNR / SSIM / VGG-LPIPS metrics
│   ├── kd_partition.py            # Offline balanced 3D KD-Tree, subtree interleaving, O(M) visibility order & RetinaGS AABBs
│   ├── amortized_selector.py      # Cross-tile amortized byte-cost heuristic & narrow-interval exact fallback
│   ├── stage_pipeline.py          # View-depth quantile stage runner, unified hybrid rasterizer & wire over-selection audit
│   ├── transmittance_sched.py     # Hybrid 2D base partition, Stage-0 hardware T_max model, Patch-First offload
│   └── cluster_model.py           # Critical-path breakdown accounting & single-board AE replay helper
├── benchmarks/
│   ├── run_cluster_distributed.py # Primary 16-node (4-32 node) AGX Orin torchrun distributed rendering & evaluation driver
│   ├── validate_multinode_cluster.py # N-node switched-Ethernet all-to-all mesh protocol & contention verification harness
│   ├── calib_multinode_net.py     # Live LAN Jetson multi-board 2 KB patch transfer & associative merge verification
│   ├── run_e2e_and_ablation.py    # Single-board AE deterministic E2E quality (FP16/FP32), traffic, ablation & audit driver
│   ├── run_sens_and_scale.py      # Single-board AE sensitivity (M, W, offload, beta) & scaling replay driver
│   ├── run_scale_gauss.py         # 1x-8x Gaussian-count scaling (up to 49.1M Gaussians / 11.58 GB FP32)
│   ├── run_overhead_scaling.py    # Memory, runtime sync+merge, and offline KD-Tree asymptotic overhead benchmarks
│   ├── export_golden_csvs.py      # Export paper E2E, quality, breakdown, ablation & mechanism CSV datasets
│   └── export_sens_scale_csvs.py  # Export paper scalability & sensitivity CSV datasets
├── scripts/
│   ├── kick_the_tires.sh          # Fast (~3 min) single-Orin smoke test (Bicycle, 4 views)
│   ├── run_cluster_16node.sh      # Primary 16-node Jetson AGX Orin 64GB torchrun cluster launcher
│   ├── launch_hetero_cluster.sh   # Arbitrary-N heterogeneous Linux/CUDA SSH launcher
│   └── reproduce_all.sh           # Full cluster reproduction (NNODES>=2 via torchrun) & 1-board AE verification suite
├── results/                       # Recorded Jetson AGX Orin 64GB JSON & CSV evaluation artifacts
├── Makefile
├── requirements.txt
└── LICENSE
```

## Hardware & Software Requirements

- **Primary Evaluation Cluster**: Homogeneous NVIDIA Jetson AGX Orin 64GB cluster (default 16 nodes, scaling up to 32 nodes, MAXN mode at 1.30 GHz) interconnected over switched 10GbE Ethernet.
- **Arbitrary-Scale & Heterogeneous GPU Deployment**: FlowGS's JIT CUDA builder (`csrc/build_ext.py`), generalized arbitrary-$N$ KD-Tree/2D partitioners (`flowgs/kd_partition.py`, `flowgs/transmittance_sched.py`), `torchrun` runtime (`benchmarks/run_cluster_distributed.py`), and pure-stdlib TCP mesh harness (`benchmarks/validate_multinode_cluster.py` + `scripts/launch_hetero_cluster.sh`) support deployment across arbitrary node counts $N \ge 2$ and heterogeneous Linux/CUDA platforms (mixed ARM64/x86\_64 CPUs, mixed CUDA compute capabilities, and arbitrary Ethernet topologies).
- **Software Stack**: CUDA 12/13, PyTorch >= 2.4 (`torch.distributed` / `torchrun`), `gsplat==1.5.3`, Python 3.10+.
- **Datasets**: Standard 30k-iteration pretrained 3DGS checkpoints (`bicycle`, `garden`, `stump`, `treehill`, `flowers`, `drjohnson` from Mip-NeRF 360 and Deep Blending) placed under `$FLOWGS_DATA_ROOT/<scene>/` with `point_cloud.ply`, `cameras.json`, and `gt/`.

## Quick Start

```bash
# 1. Lock clocks on Jetson AGX Orin, install dependencies, and build the custom CUDA extension
sudo nvpmodel -m 0 && sudo jetson_clocks
pip install -r requirements.txt
make build

# 2. Fast artifact smoke test (~3 min on a single Jetson AGX Orin 64GB)
make kick-the-tires DATA_ROOT=/path/to/3dgs_scenes

# 3. Local multi-rank distributed smoke test (verifies torchrun distributed execution on 1 Orin)
make cluster-smoke DATA_ROOT=/path/to/3dgs_scenes

# 4. Primary 16-node (or 4-32 node) Jetson AGX Orin 10GbE cluster execution (run on each node rank 0..N-1)
NNODES=16 NODE_RANK=<r> MASTER_ADDR=<RANK0_IP> make cluster-run DATA_ROOT=/path/to/3dgs_scenes

# 5. Full reproduction (runs distributed torchrun when NNODES>=2; or single-board AE deterministic audit when NNODES=1)
NNODES=16 NODE_RANK=<r> MASTER_ADDR=<RANK0_IP> make reproduce DATA_ROOT=/path/to/3dgs_scenes
# Single-board AE evaluator fallback (for evaluators with 1 Jetson AGX Orin node):
make reproduce-single-node DATA_ROOT=/path/to/3dgs_scenes
```

## Multi-Node & Heterogeneous Switched-Ethernet Deployment

FlowGS supports arbitrary-$N$ multi-node deployment across homogeneous or heterogeneous Linux/CUDA hosts (mixed ARM64/x86\_64, mixed CUDA architectures) via `benchmarks/validate_multinode_cluster.py` (all-to-all TCP mesh with `(N-1)`-to-1 incast, 4-stage async overlap, binomial-tree sync, and 1-hop 2 KB patch return):
```bash
# Option A: Automated SSH launcher across arbitrary N heterogeneous hosts:
PEERS="<IP0>:29600,<IP1>:29600,..." SSH_HOSTS="<HOST0>,<HOST1>,..." \
  FLOWGS_DATA_ROOT=$FLOWGS_DATA_ROOT bash scripts/launch_hetero_cluster.sh

# Option B: Manual launch on each rank r in 0..N-1 with identical --peers list:
python3 benchmarks/validate_multinode_cluster.py \
  --rank <r> --peers <IP0>:29600,<IP1>:29600,... \
  --data_root $FLOWGS_DATA_ROOT \
  --out results/multinode_cluster_validation.json
```

For pairwise 2-board Jetson LAN calibration and CUDA associative merge precision check:
```bash
# Receiver node:
python3 benchmarks/calib_multinode_net.py --role server --port 29580
# Sender node:
python3 benchmarks/calib_multinode_net.py --role client --host <PEER_IP> --port 29580
```

## License

Released under the MIT License (see `LICENSE`).
