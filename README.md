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
│   ├── routing.py                 # Compact 4 B/tile Stage-0 far-stage workload forecast exchange
│   ├── metrics.py                 # Concurrent multi-view request & batch latency statistics
│   ├── provenance.py              # Runtime schema & source fingerprint metadata
│   └── transmittance_sched.py     # Hybrid 2D base partition, Stage-0 hardware T_max model, Patch-First offload
├── benchmarks/
│   ├── run_cluster_distributed.py # Core N-node (4-32 node) torchrun async distributed runtime (dual CUDA streams, pinned ring buffers, non-blocking All-to-All & hidden Stage-0 sync)
│   ├── run_e2e_and_ablation.py    # 16-node 6-scene 138-view E2E performance, quality, breakdown & decoupled ablation driver
│   ├── run_sens_and_scale.py      # Multi-node sensitivity (M, W, offload, beta) & resolution/cluster/bandwidth scaling driver
│   ├── run_scale_gauss.py         # Multi-node 1x-8x Gaussian density stress test (up to 49.1M Gaussians / 11.58 GB FP32)
│   ├── run_overhead_scaling.py    # Multi-node memory footprint, live Ethernet sync+merge, and offline KD-Tree build profiler
│   ├── verify_lan_merge.py        # Pairwise Ethernet LAN 2 KB FP16 patch transfer & CUDA associative merge verifier
│   ├── export_golden_csvs.py      # Export paper E2E, quality, breakdown, ablation & mechanism CSV datasets
│   └── export_sens_scale_csvs.py  # Export paper scalability & sensitivity CSV datasets
├── scripts/
│   ├── kick_the_tires.sh          # Fast (~3 min) kernel parity suite + live 2-rank torchrun smoke test on 1 AGX Orin
│   ├── run_cluster_16node.sh      # 16-node Jetson AGX Orin 64GB torchrun cluster launcher
│   ├── shape_bandwidth.sh         # Linux tc token-bucket Ethernet rate shaping helper (e.g., 5 GbE sweep)
│   └── reproduce_all.sh           # Full 16-node (or 4-32 node) cluster reproduction & CSV export pipeline
├── tests/
│   ├── test_distributed_runtime.py # CPU/Gloo regression tests for routing, fallback dedup, returns & latency populations
│   └── test_kernel_parity.py      # Differential parity vs. gsplat 1.5.3, merge exactness, global quantile & offload test
├── results/                       # Output directory populated at runtime by evaluators
├── Makefile
├── requirements.txt
└── LICENSE
```

## Hardware & Software Requirements

- **Primary Evaluation Cluster**: Homogeneous 16-node (scaling from 4 to 32 nodes) NVIDIA Jetson AGX Orin 64GB cluster (`MAXN` mode pinned at 1.30 GHz via `nvpmodel -m 0 && jetson_clocks`) interconnected over switched 10GbE Ethernet (use Linux `tc` for lower rates. Higher rates require supporting host NICs, links and switches).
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

## Verifying a distributed run

Run `make test-cpu` with NumPy, Pillow and CPU PyTorch with Gloo. The suite uses projected intersections, three local Gloo ranks and deterministic logical partitions with 2, 4, 8, 16 and 32 ranks. It checks single-tile fallback, partial cores, skipped tiles, cost forecasts, return records and latency populations. Use `make kick-the-tires` for CUDA checks. A single board with multiple ranks can test correctness but cannot establish cluster speedups.

`make reproduce` and `make export-csv` write outputs under `results/distributed-v2/`. Set `FLOWGS_RESULTS_DIR` to isolate separate runs. Each distributed JSON records the runtime fingerprint and paper-reported aggregate metrics. To export the paper CSV tables and Markdown summary:

```bash
python3 benchmarks/export_golden_csvs.py --input results/distributed-v2/e2e_and_ablation.json
```

### Routing and quality

* For four stages, the home rank retains stages 0 and 1. Each source predicts splat intersections and remote patch groups separately for stages 2 and 3 using the base partition. The stage-0 splat exchange carries two uint16 counts (4 B/tile) per destination tile in increasing tile order, while skip-only runs omit these forecasts.
* One compact tree all-reduce (`tree_allreduce_sum`) communicates the skip bitmap, per-node loads, and bounded candidate slots (4 B/candidate encoding 4-bit quantized patch counts 0–15 and 12-bit joint cost). Both `Patch-First` and `Splat-Agnostic` share identical receive-cost models, bipartite roles, and slack guards; `Patch-First` prioritizes candidates by patch share whereas `Splat-Agnostic` ranks active tiles by joint cost. Selection uses the home partition and transport uses the updated owner, so a helper may consume its own patch locally.
* Fallback splats whose `(shard, dst)` pair has a surviving core patch on `dst` use single-tile records that bypass `M_patch`; rejected shards with no surviving core patch on `dst` are deduplicated once per `(splat, dst)`. Skipped tiles are excluded before expansion.
* Passing `--strict_all_shards` includes every active local and remote shard in the owner-routed `[z_L, z_U]` interval scan for exact intra-stage depth ordering. In `--audit` mode, `flowgs_fp32_patch` replays the FP16 route with FP32 patch payloads to separate quantization from ordering error and audit Eq. (3) over-selection.

### Timing and traffic

* Each view runs one warm-up trial followed by steady-state measured trials; frame latency is the slowest rank's wall-clock framebuffer completion time (`med_ms` reports the per-view median across trials). Reporting collectives, RGB gathering, and PSNR/SSIM/LPIPS checks run outside the timed region.
* Critical-path attribution combines directly measured per-stage Gloo waits (`comm_ms`) with proportional CUDA-event attribution of residual frame time across pre-blending (`pb_ms`) and rasterization (`be_ms`), while backend skew plus route merge form `sync_wait_ms`. `total_bytes_mb` counts serialized payloads, headers, interval exchanges, and control collectives.
* `benchmarks/run_overhead_scaling.py` isolates the control components (`tree_allreduce_sum`, C++ `resolve_route_compact_cpp`, and CUDA `launch_associative_merge`) with synthetic loads and local dummy merges, excluding forecast headers, interval exchanges, and helper returns.
* Concurrent serving runs six overlapping windows per scene starting at indices 0–5, measuring batch and per-request completion from batch release to slowest rank completion.
* `export_golden_csvs.py` exports the paper figure CSVs and `E2E_SUMMARY.md`, including the 7-step self-ablation normalized to FlowGS's interleaved pure-splat `Base` (`Base -> +Part -> +Sched -> +Hybrid -> +Pipe-S -> +Pipe -> FlowGS`). Pure `splat_only` baselines (Grendel-GS, Count-2D, LPT) bypass selector amortization and patch collectives; pure `patch_only` RetinaGS bypasses splat collectives. `BW_LABEL` labels the active link rate (`5`, `10`, `25`, `40` GbE).

## License

Released under the MIT License (see `LICENSE`).
