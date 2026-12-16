# FlowGS Real Jetson AGX Orin Silicon Audit Summary

## 1. Intra-Stage Ordering: Candidate-Only vs. Strict All-Shard (138 Views)

| Mode | Mean GT-PSNR (dB) | Mean Self-PSNR vs. FP32 (dB) | Worst Self-PSNR (dB) | Pixels > 1/255 (%) | Pixels > 0.01 (%) | Mean Traffic (MB) | Interval Sync (MB) | Fallback (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Candidate-Only (FP16) | 24.329 | 41.20 | 34.27 (`bicycle:_DSC8703`) | 6.38 | 3.16 | 34.75 | 0.16 | 12.7 |
| Candidate-Only (FP32) | 24.329 | 41.20 | 34.27 (`bicycle:_DSC8703`) | 6.38 | 3.16 | 34.75 | 0.16 | 12.7 |
| Strict All-Shard (FP16) | 24.450 | 84.72 | 72.62 (`stump:_DSC9213`) | 0.00 | 0.00 | 51.16 | 2.03 | 81.4 |
| Strict All-Shard (FP32) | 24.450 | 85.23 | 72.69 (`stump:_DSC9213`) | 0.00 | 0.00 | 51.16 | 2.03 | 81.4 |

## 2. Stage-0 Route Solver Parity & Latency (Cortex-A78AE + Orin CUDA Merge)

| Config | Packet (B) | Bit-Exact Parity | Migrated Tiles | Python Solve (us) | C++ Solve (us) | CUDA Merge (us) | C++ + Merge (us) |
|---|---:|:---:|---:|---:|---:|---:|---:|
| `1080p_N4_nfar2` | 4108 | PASS | 119 | 30231.5 | 100.3 | 51.3 | 151.6 |
| `1080p_N8_nfar2` | 4196 | PASS | 60 | 18098.3 | 63.7 | 38.4 | 102.1 |
| `1080p_N16_nfar1` | 3236 | PASS | 30 | 9218.2 | 52.8 | 36.6 | 89.4 |
| `1080p_N16_nfar2` | 4324 | PASS | 30 | 11949.5 | 54.2 | 36.8 | 90.9 |
| `1080p_N32_nfar2` | 4580 | PASS | 15 | 9211.9 | 50.6 | 34.4 | 84.9 |
| `4K_N16_nfar2` | 16420 | PASS | 119 | 54141.7 | 524.1 | 48.3 | 572.5 |

## 3. Replicated Sort-First Baseline on Jetson AGX Orin

| Scene | Gaussians | Model FP32 (GB) | Peak CUDA Mem (GB) | 100% Frontend (ms) | 1/16 Frontend (ms) | 1/16 Backend (ms) | Total Median (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bicycle_1x` | 6.13M | 1.45 | 3.48 | 46.21 | 4.21 | 3.84 | 50.05 |
| `garden_1x` | 5.83M | 1.38 | 3.30 | 78.77 | 5.25 | 3.31 | 82.03 |
| `drjohnson_1x` | 3.41M | 0.80 | 1.95 | 25.25 | 4.27 | 1.61 | 26.88 |
| `bicycle_8x` | 49.06M | 11.58 | 18.75 | 415.37 | 12.79 | 84.35 | 478.49 |

## 4. Compact FP16 2D Splat Count-2D Encoding Trade-Off

| Scene | Encoding | Wire Bytes | Mean GT-PSNR (dB) | Mean Self-PSNR vs. FP32 (dB) | Mean Traffic (MB) |
|---|---|---:|---:|---:|---:|
| bicycle | `fp32_48B` | 48 | 23.759 | 99.00 | 76.43 |
| bicycle | `compact_32B_fp32xyz` | 32 | 23.612 | 55.71 | 50.95 |
| bicycle | `compact_28B_fp32xy` | 28 | 23.612 | 55.71 | 44.58 |
| bicycle | `compact_24B_all_fp16` | 24 | 23.749 | 37.25 | 38.21 |
| garden | `fp32_48B` | 48 | 25.241 | 99.00 | 94.32 |
| garden | `compact_32B_fp32xyz` | 32 | 25.256 | 64.45 | 62.88 |
| garden | `compact_28B_fp32xy` | 28 | 25.256 | 64.45 | 55.02 |
| garden | `compact_24B_all_fp16` | 24 | 25.192 | 38.23 | 47.16 |
| drjohnson | `fp32_48B` | 48 | 28.433 | 99.00 | 27.88 |
| drjohnson | `compact_32B_fp32xyz` | 32 | 28.346 | 62.61 | 18.59 |
| drjohnson | `compact_28B_fp32xy` | 28 | 28.346 | 62.61 | 16.27 |
| drjohnson | `compact_24B_all_fp16` | 24 | 28.380 | 51.73 | 13.94 |

## 5. Helper (0, 1) Execution vs. Local Continuation on Migrated Tiles (138 Views)

| Scene | Migrated Tiles | Median $T^{(0)}_{\max}$ | P10 $T^{(0)}_{\max}$ | Helper / Local Cycles | New-Straggler Views | Far-Peak Cycle Reduction (%) |
|---|---:|---:|---:|---:|---:|---:|
| bicycle | 920 | 0.994 | 0.975 | 1.039x | 0/25 (0.0%) | 11.4 |
| garden | 837 | 1.000 | 0.991 | 1.005x | 0/24 (0.0%) | 4.3 |
| stump | 523 | 0.991 | 0.955 | 1.101x | 0/16 (0.0%) | 2.5 |
| treehill | 758 | 0.989 | 0.964 | 1.573x | 0/18 (0.0%) | 2.5 |
| flowers | 751 | 1.000 | 0.943 | 1.030x | 0/22 (0.0%) | 4.0 |
| drjohnson | 1010 | 0.984 | 0.941 | 1.070x | 0/33 (0.0%) | 3.9 |

