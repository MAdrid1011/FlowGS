# FlowGS 16-Node Jetson AGX Orin Evaluation Summary

## 1. End-to-End Quality and Performance: Default vs. Strict All-Shard (138 Views)

| Mode | Geomean FPS | Scene P95 (ms) | Pooled P95 (ms) | 60-FPS SLO (%) | Mean Traffic (MB) | Mean GT-PSNR (dB) | Mean Self-PSNR (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| FlowGS (Default) | 142.4 | 8.36 | 9.66 | 100.0 | 36.35 | 24.33 | 41.20 |
| FlowGS-Strict | 136.1 | 8.78 | 10.14 | 100.0 | 41.40 | 24.45 | 84.72 |

## 2. Unified Critical-Path Breakdown (6-Scene Mean, 16-Node 10GbE)

| Scene | Frontend (ms) | Pre-blend (ms) | Comm. (ms) | Backend (ms) | Sync/Wait (ms) | Total (ms) | Overlap (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bicycle | 3.97 | 1.27 | 2.63 | 1.03 | 0.40 | 9.30 | 31.6 |
| Garden | 3.79 | 1.39 | 2.49 | 0.62 | 0.40 | 8.68 | 30.8 |
| Stump | 3.27 | 0.66 | 2.15 | 0.70 | 0.40 | 7.18 | 25.7 |
| Treehill | 2.51 | 0.58 | 1.84 | 0.62 | 0.36 | 5.91 | 29.6 |
| Flowers | 2.38 | 0.48 | 1.76 | 0.57 | 0.35 | 5.54 | 30.5 |
| DrJohnson | 3.70 | 0.33 | 1.57 | 0.87 | 0.42 | 6.89 | 39.2 |
| **Mean** | **3.27** | **0.78** | **2.07** | **0.74** | **0.39** | **7.25** | **31.2** |

## 3. Stage-0 Tree All-Reduce, C++ Route Solver, and CUDA Merge (4--32 Nodes)

| Nodes (N) | Tree All-Reduce (us) | C++ Solve (us) | CUDA Merge (us) | Total Control (us) |
|---:|---:|---:|---:|---:|
| 4 | 62.6 | 100.3 | 51.3 | 214.2 |
| 8 | 94.1 | 63.7 | 38.4 | 196.2 |
| 16 | 126.0 | 54.2 | 36.8 | 217.0 |
| 32 | 158.7 | 50.6 | 34.4 | 243.7 |

## 4. Reference Controls (16-Node Jetson AGX Orin)

- **Replicated Sort-First**: 50.05 ms (Bicycle), 82.03 ms (Garden), 26.88 ms (DrJohnson), 478.49 ms and 18.75 GB peak CUDA memory (8x Bicycle).
- **Compact FP16 Splat Count-2D**: 32 B (`50.95 / 62.88 / 18.59 MB`, `55.7--64.5 dB` self-PSNR, `-0.15 dB` Bicycle GT drop); 24 B (`37.25--38.23 dB` outdoor self-PSNR).
- **Helper (0, 1) Continuation Audit (138 Views, 4,799 Migrated Tiles)**: `1.005x--1.101x` helper/local cycles on five scenes (`1.573x` on Treehill), `0/138` new-straggler views, `2.5%--11.4%` far-stage peak GPU cycle reduction.
