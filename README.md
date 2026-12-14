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

`make reproduce` and `make export-csv` use `results/distributed-v2/`. Set `FLOWGS_RESULTS_DIR` to isolate different runs. Each distributed JSON includes a source fingerprint. The exporters reject older summaries that lack raw timing records or use different runtime versions. For an individual audited run:

```bash
python3 benchmarks/export_golden_csvs.py --input results/distributed-v2/e2e_and_ablation.json
```

### Routing and quality

* For four stages, the home rank retains stages 0 and 1. Each source predicts splat intersections and remote patch groups separately for stages 2 and 3, using the base partition. The existing stage-0 splat exchange carries two uint16 counts (4 B/tile) per destination tile in increasing tile order. Each owner adds its own compute work and charges only remote input to its receive estimate. The cluster sends `4 * (N - 1) * ntiles` extra bytes for these predictions. Skip-only runs omit them.
* One compact SUM communicates the skip bitmap, per-node loads and bounded candidate slots (4 B/candidate encoding 4-bit quantized patch counts 0–15 and 12-bit joint cost). Its size excludes the prediction headers. Both `Patch-First` and `Splat-Agnostic` share identical receive-cost models, bipartite roles and slack guards; `Patch-First` restricts and weights candidates by patch share whereas `Splat-Agnostic` ranks any active tile by joint cost. Selection uses the home partition and transport uses the updated owner. A helper may consume a patch locally. Interval fallback can still remove all predicted cores. Inspect `migrated_core_patches` for the realized count.
* An exact fallback record suppresses normal bounding-box expansion for its shard and tile even when no patch survives. The exact record itself bypasses the mask. Skipped tiles are excluded at expansion too.
* In an audit, `flowgs_fp32_patch` replays the final FP16 home, skip and migration decisions with FP32 core and return payloads. Its timings include extra diagnostics and exclude online planning. Use it for quality only. `route_tiles` gives the final trial's tile, home and helper IDs. Over-selection uses the replay and prices FP16 payloads. Fallback and over-selection statistics are summed over source ranks.

### Timing and traffic

* The JSON `trial_audit` array contains all measured repetitions after one warm-up. Each frame ends at the slowest rank's synchronized framebuffer completion. Reporting collectives, RGB gathering and quality checks follow timing. `med_ms` is the median of these rank maxima. The top-level traffic, routing and image fields refer to the last trial. The CSV `trial_audit.csv` preserves each repetition.
* `interval_exchange_ms` covers both owner-routed exchanges and interval reduction on the critical rank per stage (enabled uniformly for both `amortized` and `raw_count` hybrid modes). `route_apply_ms` covers exposed routing wait, scheduling and application. Backend time (`be_ms`) is recorded uniformly via CUDA events across unpack, deduplication, sorting, and rasterization on `stream_rast` for all methods. `total_bytes` counts serialized records, headers, interval messages and active length exchanges, with ring estimates for all-reduces. It excludes transport framing and post-frame reporting. The separate overhead profiler uses synthetic loads and dummy local merges. `run_sens_and_scale.py` sweeps `beta` across `[0.00, 0.15, 0.25, 0.40, 0.60, 1.00]` (where `1.00` disables active-tile transmittance weighting).
* Concurrent serving keeps up to six overlapping windows, starting at indices 0 through 5 and wrapping at the scene boundary. All requests in a window arrive together. For each request take the maximum rank completion time since release, then take the maximum request time for the batch. Reductions run after the last request. `concurrent_latency.csv` reports separate per-scene request and batch P95/P99 values and sample counts. Check `requests` for the individual view IDs and times. A one-view synthetic smoke run repeats that view.
* `export_golden_csvs.py` emits the 4-step self-ablation normalized to FlowGS's interleaved KD-Tree pure-splat `Base` (`fig10_ablation_*.csv`: `Base -> +Hybrid -> +Pipe -> FlowGS`), alongside `ablation_controlled.csv` covering `Count-2D`, fixed-$W=4$ synchronous control (`m1_pipe_sync`), Skip-only (`m2_skip`), transmittance-off $\beta=1.0$ (`m2_beta1`), and `Splat-Agnostic` (`m2_agnostic`). Fig. 12(a) traffic exports (`fig11a_m1_traffic.csv`) align directly with current-view `Count-2D`. Pure `splat_only` baselines (Grendel-GS, Count-2D, LPT) bypass selector amortization/grouping and patch collectives entirely; pure `patch_only` RetinaGS bypasses splat collectives entirely. `BW_LABEL` is a configuration label. Record physical NIC, negotiated rate and measured throughput separately.

## License

Released under the MIT License (see `LICENSE`).
