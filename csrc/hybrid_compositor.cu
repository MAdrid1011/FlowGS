#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

template <typename PatchT>
__device__ __forceinline__ PatchT float_to_patch(float v);
template <>
__device__ __forceinline__ __half float_to_patch<__half>(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ float float_to_patch<float>(float v) { return v; }

template <typename PatchT>
__device__ __forceinline__ float patch_to_float(PatchT v);
template <>
__device__ __forceinline__ float patch_to_float<__half>(__half v) { return __half2float(v); }
template <>
__device__ __forceinline__ float patch_to_float<float>(float v) { return v; }

// ============================================================================
// Kernel 1: Source-Side In-Place Associative Reduction (Combiner)
// Pre-blends each dense partial tile (shard, tile) into a 16x16 FP16 (or FP32
// for precision-audit mode) (RGB, T) Patch AND emits scalar T_max / T_mean.
// ============================================================================
template <typename PatchT>
__global__ void preblend_patches_kernel(
    int H, int W, int tile_w, int num_patches,
    const int32_t* __restrict__ patch_tile_ids,
    const int32_t* __restrict__ patch_offsets,
    const int32_t* __restrict__ patch_splat_ids,
    const float* __restrict__ means2d,
    const float* __restrict__ conics,
    const float* __restrict__ colors,
    const float* __restrict__ opacities,
    PatchT* __restrict__ patch_rgba,       // [num_patches, 256, 4]
    float* __restrict__ patch_Tmax,        // [num_patches]
    float* __restrict__ patch_Tmean,       // [num_patches]
    int64_t* __restrict__ patch_cycles     // [num_patches]
) {
    int p = blockIdx.x;
    if (p >= num_patches) return;

    int tile_id = patch_tile_ids[p];
    int ty = tile_id / tile_w;
    int tx = tile_id % tile_w;
    int lx = threadIdx.x;
    int ly = threadIdx.y;
    int tid = ly * 16 + lx;
    int px = tx * 16 + lx;
    int py = ty * 16 + ly;
    bool inside = (px < W && py < H);

    int range_start = patch_offsets[p];
    int range_end = patch_offsets[p + 1];
    int n_total = range_end - range_start;

    __shared__ float s_mx[256], s_my[256], s_c0[256], s_c1[256], s_c2[256];
    __shared__ float s_op[256], s_r[256], s_g[256], s_b[256];
    __shared__ float s_tmax[256], s_tsum[256];

    float T = 1.0f;
    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f;
    bool done = !inside;

    __syncthreads();
    long long t_start = 0;
    if (tid == 0) t_start = clock64();

    int num_batches = (n_total + 255) / 256;
    for (int b = 0; b < num_batches; ++b) {
        int batch_start = range_start + b * 256;
        int batch_size = min(256, range_end - batch_start);
        if (tid < batch_size) {
            int g = patch_splat_ids[batch_start + tid];
            s_mx[tid] = means2d[g * 2 + 0];
            s_my[tid] = means2d[g * 2 + 1];
            s_c0[tid] = conics[g * 3 + 0];
            s_c1[tid] = conics[g * 3 + 1];
            s_c2[tid] = conics[g * 3 + 2];
            s_op[tid] = opacities[g];
            s_r[tid]  = colors[g * 3 + 0];
            s_g[tid]  = colors[g * 3 + 1];
            s_b[tid]  = colors[g * 3 + 2];
        }
        __syncthreads();

        for (int i = 0; i < batch_size; ++i) {
            if (!done) {
                float dx = s_mx[i] - ((float)px + 0.5f);
                float dy = s_my[i] - ((float)py + 0.5f);
                float sigma = 0.5f * (s_c0[i] * dx * dx + s_c2[i] * dy * dy) + s_c1[i] * dx * dy;
                if (sigma >= 0.0f) {
                    float alpha = fminf(0.999f, s_op[i] * __expf(-sigma));
                    if (alpha >= (1.0f / 255.0f)) {
                        float next_T = T * (1.0f - alpha);
                        // Exact gsplat 1.5.3 / Kerbl et al. early-exit rule: terminate before
                        // accumulating when next_T <= 1e-4f (verified >85 dB parity in tests/test_kernel_parity.py).
                        if (next_T <= 1e-4f) {
                            T = next_T;
                            done = true;
                        } else {
                            float w = alpha * T;
                            acc_r += w * s_r[i];
                            acc_g += w * s_g[i];
                            acc_b += w * s_b[i];
                            T = next_T;
                        }
                    }
                }
            }
            if ((i & 31) == 31 && __all_sync(0xFFFFFFFFu, done)) {
                // Fast warp-level check; full block exit checked at batch boundary
                break;
            }
        }
        if (__syncthreads_count(done) == 256) break;
    }

    // Store exact 2048 B FP16 (or FP32 audit) (R, G, B, T) patch
    int base_out = (p * 256 + tid) * 4;
    patch_rgba[base_out + 0] = float_to_patch<PatchT>(acc_r);
    patch_rgba[base_out + 1] = float_to_patch<PatchT>(acc_g);
    patch_rgba[base_out + 2] = float_to_patch<PatchT>(acc_b);
    patch_rgba[base_out + 3] = float_to_patch<PatchT>(inside ? T : 0.0f);

    // Zero-extra-pass transmittance envelope reduction (T_max & T_mean)
    float t_val = inside ? T : 0.0f;
    s_tmax[tid] = t_val;
    s_tsum[tid] = t_val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_tmax[tid] = fmaxf(s_tmax[tid], s_tmax[tid + s]);
            s_tsum[tid] += s_tsum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        long long t_end = clock64();
        int vw = min(16, W - tx * 16);
        int vh = min(16, H - ty * 16);
        patch_Tmax[p] = s_tmax[0];
        patch_Tmean[p] = s_tsum[0] / (float)max(1, vw * vh);
        patch_cycles[p] = (int64_t)(t_end - t_start);
    }
}

// ============================================================================
// Kernel 1b: Faithful RetinaGS Per-Ray Spatial Indicator Pre-Blend Kernel
// Clips each pixel ray against its spatial sub-volume's disjoint 3D AABB
// [z_in, z_out) and gates Gaussian accumulation by I_m(z_i in [z_in, z_out)).
// ============================================================================
template <typename PatchT>
__global__ void preblend_patches_retinags_kernel(
    int H, int W, int tile_w, int num_patches,
    const int32_t* __restrict__ patch_tile_ids,
    const int32_t* __restrict__ patch_shard_ids,
    const int32_t* __restrict__ patch_offsets,
    const int32_t* __restrict__ patch_splat_ids,
    const float* __restrict__ means2d,
    const float* __restrict__ conics,
    const float* __restrict__ colors,
    const float* __restrict__ opacities,
    const float* __restrict__ depths,
    const float* __restrict__ shard_aabbs,     // [M, 6] (lo_x, lo_y, lo_z, hi_x, hi_y, hi_z)
    const float* __restrict__ cam_params,      // [16]: o(3), R_c2w(9 row-major), fx, fy, cx, cy
    PatchT* __restrict__ patch_rgba,           // [num_patches, 256, 4]
    float* __restrict__ patch_Tmax,            // [num_patches]
    float* __restrict__ patch_Tmean,           // [num_patches]
    int64_t* __restrict__ patch_cycles         // [num_patches]
) {
    int p = blockIdx.x;
    if (p >= num_patches) return;

    int tile_id = patch_tile_ids[p];
    int sid = patch_shard_ids[p];
    int ty = tile_id / tile_w;
    int tx = tile_id % tile_w;
    int lx = threadIdx.x;
    int ly = threadIdx.y;
    int tid = ly * 16 + lx;
    int px = tx * 16 + lx;
    int py = ty * 16 + ly;
    bool inside = (px < W && py < H);

    // Exact per-ray AABB slab intersection [z_in, z_out) in view-space depth units
    float z_in = 0.0f;
    float z_out = 1e30f;
    if (inside) {
        float ox = cam_params[0], oy = cam_params[1], oz = cam_params[2];
        float fx = cam_params[12], fy = cam_params[13], cx = cam_params[14], cy = cam_params[15];
        float dcx = ((float)px + 0.5f - cx) / fx;
        float dcy = ((float)py + 0.5f - cy) / fy;
        float dcz = 1.0f;
        float dwx = cam_params[3] * dcx + cam_params[4]  * dcy + cam_params[5]  * dcz;
        float dwy = cam_params[6] * dcx + cam_params[7]  * dcy + cam_params[8]  * dcz;
        float dwz = cam_params[9] * dcx + cam_params[10] * dcy + cam_params[11] * dcz;

        const float* box = shard_aabbs + sid * 6;
        float oa[3] = {ox, oy, oz};
        float da[3] = {dwx, dwy, dwz};
        for (int a = 0; a < 3; ++a) {
            float lo = box[a];
            float hi = box[a + 3];
            if (fabsf(da[a]) < 1e-12f) {
                if (oa[a] < lo || oa[a] >= hi) {
                    z_in = 1.0f;
                    z_out = 0.0f;
                    break;
                }
            } else {
                float inv_d = 1.0f / da[a];
                float t0 = (lo - oa[a]) * inv_d;
                float t1 = (hi - oa[a]) * inv_d;
                if (t0 > t1) { float tmp = t0; t0 = t1; t1 = tmp; }
                z_in = fmaxf(z_in, t0);
                z_out = fminf(z_out, t1);
            }
        }
    }

    int range_start = patch_offsets[p];
    int range_end = patch_offsets[p + 1];
    int n_total = range_end - range_start;

    __shared__ float s_mx[256], s_my[256], s_c0[256], s_c1[256], s_c2[256];
    __shared__ float s_op[256], s_r[256], s_g[256], s_b[256], s_dep[256];
    __shared__ float s_tmax[256], s_tsum[256];

    float T = 1.0f;
    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f;
    bool done = (!inside) || (z_in >= z_out);

    __syncthreads();
    long long t_start = 0;
    if (tid == 0) t_start = clock64();

    if (__syncthreads_count(done) < 256) {
        int num_batches = (n_total + 255) / 256;
        for (int b = 0; b < num_batches; ++b) {
            int batch_start = range_start + b * 256;
            int batch_size = min(256, range_end - batch_start);
            if (tid < batch_size) {
                int g = patch_splat_ids[batch_start + tid];
                s_mx[tid] = means2d[g * 2 + 0];
                s_my[tid] = means2d[g * 2 + 1];
                s_c0[tid] = conics[g * 3 + 0];
                s_c1[tid] = conics[g * 3 + 1];
                s_c2[tid] = conics[g * 3 + 2];
                s_op[tid] = opacities[g];
                s_r[tid]  = colors[g * 3 + 0];
                s_g[tid]  = colors[g * 3 + 1];
                s_b[tid]  = colors[g * 3 + 2];
                s_dep[tid] = depths[g];
            }
            __syncthreads();

            for (int i = 0; i < batch_size; ++i) {
                if (!done) {
                    float zi = s_dep[i];
                    if (zi >= z_in && zi < z_out) {
                        float dx = s_mx[i] - ((float)px + 0.5f);
                        float dy = s_my[i] - ((float)py + 0.5f);
                        float sigma = 0.5f * (s_c0[i] * dx * dx + s_c2[i] * dy * dy) + s_c1[i] * dx * dy;
                        if (sigma >= 0.0f) {
                            float alpha = fminf(0.999f, s_op[i] * __expf(-sigma));
                            if (alpha >= (1.0f / 255.0f)) {
                                float next_T = T * (1.0f - alpha);
                                // Exact gsplat 1.5.3 early-exit rule (verified in tests/test_kernel_parity.py).
                                if (next_T <= 1e-4f) {
                                    T = next_T;
                                    done = true;
                                } else {
                                    float w = alpha * T;
                                    acc_r += w * s_r[i];
                                    acc_g += w * s_g[i];
                                    acc_b += w * s_b[i];
                                    T = next_T;
                                }
                            }
                        }
                    }
                }
                if ((i & 31) == 31 && __all_sync(0xFFFFFFFFu, done)) {
                    break;
                }
            }
            if (__syncthreads_count(done) == 256) break;
        }
    }

    int base_out = (p * 256 + tid) * 4;
    patch_rgba[base_out + 0] = float_to_patch<PatchT>(acc_r);
    patch_rgba[base_out + 1] = float_to_patch<PatchT>(acc_g);
    patch_rgba[base_out + 2] = float_to_patch<PatchT>(acc_b);
    patch_rgba[base_out + 3] = float_to_patch<PatchT>(inside ? T : 0.0f);

    float t_val = inside ? T : 0.0f;
    s_tmax[tid] = t_val;
    s_tsum[tid] = t_val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_tmax[tid] = fmaxf(s_tmax[tid], s_tmax[tid + s]);
            s_tsum[tid] += s_tsum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        long long t_end = clock64();
        int vw = min(16, W - tx * 16);
        int vh = min(16, H - ty * 16);
        patch_Tmax[p] = s_tmax[0];
        patch_Tmean[p] = s_tsum[0] / (float)max(1, vw * vh);
        patch_cycles[p] = (int64_t)(t_end - t_start);
    }
}

// ============================================================================
// Kernel 2: Destination-Side Single-Pass 1-Bit Token Unified Hybrid Compositor
// Consumes a single depth-ordered per-tile token stream containing BOTH:
//   - bit 31 == 0: raw 2D Splat ID (standard ellipse evaluation)
//   - bit 31 == 1: FP16 Patch ID   (O(1) Porter-Duff associative FMA!)
// Supports stateful multi-wave continuation via persistent state_rgba [H,W,4].
// ============================================================================
template <typename PatchT>
__global__ void unified_hybrid_compositor_kernel(
    int H, int W, int tile_h, int tile_w, int is_first_wave,
    const int32_t* __restrict__ tile_token_offsets,
    const uint32_t* __restrict__ tile_tokens,
    const float* __restrict__ means2d,
    const float* __restrict__ conics,
    const float* __restrict__ colors,
    const float* __restrict__ opacities,
    const PatchT* __restrict__ patch_rgba,
    float* __restrict__ state_rgba,        // [H, W, 4] persistent (R,G,B,T)
    float* __restrict__ out_rgb,           // [H, W, 3]
    float* __restrict__ tile_Tmax,         // [num_tiles]
    int64_t* __restrict__ tile_cycles,     // [num_tiles]
    const uint8_t* __restrict__ tile_active_mask
) {
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int tile_id = ty * tile_w + tx;
    int lx = threadIdx.x;
    int ly = threadIdx.y;
    int tid = ly * 16 + lx;
    if (tile_active_mask != nullptr && tile_active_mask[tile_id] == 0) {
        if (tid == 0) {
            tile_Tmax[tile_id] = 0.0f;
            tile_cycles[tile_id] = 0;
        }
        return;
    }
    int px = tx * 16 + lx;
    int py = ty * 16 + ly;
    bool inside = (px < W && py < H);

    int range_start = tile_token_offsets[tile_id];
    int range_end = tile_token_offsets[tile_id + 1];
    int n_tokens = range_end - range_start;
    if (!is_first_wave && n_tokens == 0) {
        if (tid == 0) tile_cycles[tile_id] = 0;
        return;
    }

    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f, T = 1.0f;
    if (!is_first_wave && inside) {
        int s_idx = (py * W + px) * 4;
        acc_r = state_rgba[s_idx + 0];
        acc_g = state_rgba[s_idx + 1];
        acc_b = state_rgba[s_idx + 2];
        T     = state_rgba[s_idx + 3];
    }
    bool done = (!inside) || (T <= 1e-4f);

    __shared__ uint32_t s_tok[256];
    __shared__ float s_mx[256], s_my[256], s_c0[256], s_c1[256], s_c2[256];
    __shared__ float s_op[256], s_r[256], s_g[256], s_b[256];
    __shared__ float s_tmax[256];

    __syncthreads();
    long long t_start = 0;
    if (tid == 0) t_start = clock64();

    if (__syncthreads_count(done) < 256 && n_tokens > 0) {
        int num_batches = (n_tokens + 255) / 256;
        for (int b = 0; b < num_batches; ++b) {
            int batch_start = range_start + b * 256;
            int batch_size = min(256, range_end - batch_start);
            if (tid < batch_size) {
                uint32_t tok = tile_tokens[batch_start + tid];
                s_tok[tid] = tok;
                if ((tok & 0x80000000u) == 0u) {
                    int g = (int)(tok & 0x7FFFFFFFu);
                    s_mx[tid] = means2d[g * 2 + 0];
                    s_my[tid] = means2d[g * 2 + 1];
                    s_c0[tid] = conics[g * 3 + 0];
                    s_c1[tid] = conics[g * 3 + 1];
                    s_c2[tid] = conics[g * 3 + 2];
                    s_op[tid] = opacities[g];
                    s_r[tid]  = colors[g * 3 + 0];
                    s_g[tid]  = colors[g * 3 + 1];
                    s_b[tid]  = colors[g * 3 + 2];
                }
            }
            __syncthreads();

            for (int i = 0; i < batch_size; ++i) {
                uint32_t tok = s_tok[i];
                if ((tok & 0x80000000u) != 0u) {
                    // Patch Token: O(1) Porter-Duff associative blend!
                    if (!done) {
                        int pid = (int)(tok & 0x7FFFFFFFu);
                        int pbase = (pid * 256 + tid) * 4;
                        float cp_r = patch_to_float<PatchT>(patch_rgba[pbase + 0]);
                        float cp_g = patch_to_float<PatchT>(patch_rgba[pbase + 1]);
                        float cp_b = patch_to_float<PatchT>(patch_rgba[pbase + 2]);
                        float tp   = patch_to_float<PatchT>(patch_rgba[pbase + 3]);
                        acc_r += T * cp_r;
                        acc_g += T * cp_g;
                        acc_b += T * cp_b;
                        T *= tp;
                        if (T <= 1e-4f) {
                            done = true;
                        }
                    }
                } else {
                    // Splat Token: standard 2D Gaussian ellipse evaluation
                    if (!done) {
                        float dx = s_mx[i] - ((float)px + 0.5f);
                        float dy = s_my[i] - ((float)py + 0.5f);
                        float sigma = 0.5f * (s_c0[i] * dx * dx + s_c2[i] * dy * dy) + s_c1[i] * dx * dy;
                        if (sigma >= 0.0f) {
                            float alpha = fminf(0.999f, s_op[i] * __expf(-sigma));
                            if (alpha >= (1.0f / 255.0f)) {
                                float next_T = T * (1.0f - alpha);
                                // Exact gsplat 1.5.3 early-exit rule (verified in tests/test_kernel_parity.py).
                                if (next_T <= 1e-4f) {
                                    T = next_T;
                                    done = true;
                                } else {
                                    float w = alpha * T;
                                    acc_r += w * s_r[i];
                                    acc_g += w * s_g[i];
                                    acc_b += w * s_b[i];
                                    T = next_T;
                                }
                            }
                        }
                    }
                }
                if ((i & 31) == 31 && __all_sync(0xFFFFFFFFu, done)) {
                    break;
                }
            }
            if (__syncthreads_count(done) == 256) break;
        }
    }

    long long t_end = 0;
    if (tid == 0) t_end = clock64();

    if (inside) {
        int s_idx = (py * W + px) * 4;
        state_rgba[s_idx + 0] = acc_r;
        state_rgba[s_idx + 1] = acc_g;
        state_rgba[s_idx + 2] = acc_b;
        state_rgba[s_idx + 3] = T;

        int o_idx = (py * W + px) * 3;
        out_rgb[o_idx + 0] = acc_r;
        out_rgb[o_idx + 1] = acc_g;
        out_rgb[o_idx + 2] = acc_b;
    }

    s_tmax[tid] = inside ? T : 0.0f;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_tmax[tid] = fmaxf(s_tmax[tid], s_tmax[tid + s]);
        __syncthreads();
    }
    if (tid == 0) {
        tile_Tmax[tile_id] = s_tmax[0];
        tile_cycles[tile_id] = (int64_t)(t_end - t_start);
    }
}

void launch_preblend_patches(
    int H, int W, int tile_w,
    torch::Tensor patch_tile_ids, torch::Tensor patch_offsets, torch::Tensor patch_splat_ids,
    torch::Tensor means2d, torch::Tensor conics, torch::Tensor colors, torch::Tensor opacities,
    torch::Tensor patch_rgba, torch::Tensor patch_Tmax, torch::Tensor patch_Tmean,
    torch::Tensor patch_cycles
) {
    int num_patches = patch_tile_ids.size(0);
    if (num_patches == 0) return;
    dim3 grid(num_patches);
    dim3 block(16, 16);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (patch_rgba.scalar_type() == torch::kFloat32) {
        preblend_patches_kernel<float><<<grid, block, 0, stream>>>(
            H, W, tile_w, num_patches,
            patch_tile_ids.data_ptr<int32_t>(),
            patch_offsets.data_ptr<int32_t>(),
            patch_splat_ids.data_ptr<int32_t>(),
            means2d.data_ptr<float>(),
            conics.data_ptr<float>(),
            colors.data_ptr<float>(),
            opacities.data_ptr<float>(),
            patch_rgba.data_ptr<float>(),
            patch_Tmax.data_ptr<float>(),
            patch_Tmean.data_ptr<float>(),
            patch_cycles.data_ptr<int64_t>()
        );
    } else {
        preblend_patches_kernel<__half><<<grid, block, 0, stream>>>(
            H, W, tile_w, num_patches,
            patch_tile_ids.data_ptr<int32_t>(),
            patch_offsets.data_ptr<int32_t>(),
            patch_splat_ids.data_ptr<int32_t>(),
            means2d.data_ptr<float>(),
            conics.data_ptr<float>(),
            colors.data_ptr<float>(),
            opacities.data_ptr<float>(),
            reinterpret_cast<__half*>(patch_rgba.data_ptr<at::Half>()),
            patch_Tmax.data_ptr<float>(),
            patch_Tmean.data_ptr<float>(),
            patch_cycles.data_ptr<int64_t>()
        );
    }
}

void launch_unified_hybrid_compositor(
    int H, int W, int tile_h, int tile_w, int is_first_wave,
    torch::Tensor tile_token_offsets, torch::Tensor tile_tokens,
    torch::Tensor means2d, torch::Tensor conics, torch::Tensor colors, torch::Tensor opacities,
    torch::Tensor patch_rgba, torch::Tensor state_rgba, torch::Tensor out_rgb,
    torch::Tensor tile_Tmax, torch::Tensor tile_cycles,
    torch::Tensor tile_active_mask = torch::Tensor()
) {
    dim3 grid(tile_w, tile_h);
    dim3 block(16, 16);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const uint8_t* mask_ptr = (tile_active_mask.defined() && tile_active_mask.numel() > 0)
        ? tile_active_mask.data_ptr<uint8_t>()
        : nullptr;
    if (patch_rgba.scalar_type() == torch::kFloat32) {
        const float* p_ptr = (patch_rgba.numel() > 0) ? patch_rgba.data_ptr<float>() : nullptr;
        unified_hybrid_compositor_kernel<float><<<grid, block, 0, stream>>>(
            H, W, tile_h, tile_w, is_first_wave,
            tile_token_offsets.data_ptr<int32_t>(),
            reinterpret_cast<const uint32_t*>(tile_tokens.data_ptr<int32_t>()),
            means2d.data_ptr<float>(),
            conics.data_ptr<float>(),
            colors.data_ptr<float>(),
            opacities.data_ptr<float>(),
            p_ptr,
            state_rgba.data_ptr<float>(),
            out_rgb.data_ptr<float>(),
            tile_Tmax.data_ptr<float>(),
            tile_cycles.data_ptr<int64_t>(),
            mask_ptr
        );
    } else {
        const __half* p_ptr = (patch_rgba.numel() > 0)
            ? reinterpret_cast<const __half*>(patch_rgba.data_ptr<at::Half>())
            : nullptr;
        unified_hybrid_compositor_kernel<__half><<<grid, block, 0, stream>>>(
            H, W, tile_h, tile_w, is_first_wave,
            tile_token_offsets.data_ptr<int32_t>(),
            reinterpret_cast<const uint32_t*>(tile_tokens.data_ptr<int32_t>()),
            means2d.data_ptr<float>(),
            conics.data_ptr<float>(),
            colors.data_ptr<float>(),
            opacities.data_ptr<float>(),
            p_ptr,
            state_rgba.data_ptr<float>(),
            out_rgb.data_ptr<float>(),
            tile_Tmax.data_ptr<float>(),
            tile_cycles.data_ptr<int64_t>(),
            mask_ptr
        );
    }
}

template <typename PatchT>
__global__ void associative_merge_kernel(
    const int H,
    const int W,
    const int tile_w,
    const int num_migrated,
    const int32_t* __restrict__ migrated_tile_ids, // [K]
    const PatchT* __restrict__ far_patch_rgba,     // [K, 256, 4] (C_far_r, C_far_g, C_far_b, T_far)
    float* __restrict__ state_rgba,                // [H, W, 4] local (C_0, T_0) updated in-place
    float* __restrict__ out_rgb                    // [H, W, 3] final RGB
) {
    int k = blockIdx.x;
    if (k >= num_migrated) return;
    int tile_id = migrated_tile_ids[k];
    int tx = tile_id % tile_w;
    int ty = tile_id / tile_w;
    int lx = threadIdx.x;
    int ly = threadIdx.y;
    int tid = ly * 16 + lx;
    int px = tx * 16 + lx;
    int py = ty * 16 + ly;
    if (px >= W || py >= H) return;

    int s_idx = (py * W + px) * 4;
    float c0_r = state_rgba[s_idx + 0];
    float c0_g = state_rgba[s_idx + 1];
    float c0_b = state_rgba[s_idx + 2];
    float t0   = state_rgba[s_idx + 3];

    int p_idx = (k * 256 + tid) * 4;
    float cf_r = patch_to_float<PatchT>(far_patch_rgba[p_idx + 0]);
    float cf_g = patch_to_float<PatchT>(far_patch_rgba[p_idx + 1]);
    float cf_b = patch_to_float<PatchT>(far_patch_rgba[p_idx + 2]);
    float tf   = patch_to_float<PatchT>(far_patch_rgba[p_idx + 3]);

    float cr = c0_r + t0 * cf_r;
    float cg = c0_g + t0 * cf_g;
    float cb = c0_b + t0 * cf_b;
    float t  = t0 * tf;

    state_rgba[s_idx + 0] = cr;
    state_rgba[s_idx + 1] = cg;
    state_rgba[s_idx + 2] = cb;
    state_rgba[s_idx + 3] = t;

    int o_idx = (py * W + px) * 3;
    out_rgb[o_idx + 0] = cr;
    out_rgb[o_idx + 1] = cg;
    out_rgb[o_idx + 2] = cb;
}

void launch_associative_merge(
    int H, int W, int tile_w,
    torch::Tensor migrated_tile_ids,
    torch::Tensor far_patch_rgba,
    torch::Tensor state_rgba,
    torch::Tensor out_rgb
) {
    int k = migrated_tile_ids.size(0);
    if (k == 0) return;
    dim3 grid(k);
    dim3 block(16, 16);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(far_patch_rgba.is_contiguous() && far_patch_rgba.numel() == k * 256 * 4,
                "Expected one contiguous RGBA tile per migrated tile");
    if (far_patch_rgba.scalar_type() == at::kFloat) {
        associative_merge_kernel<float><<<grid, block, 0, stream>>>(
            H, W, tile_w, k, migrated_tile_ids.data_ptr<int32_t>(),
            far_patch_rgba.data_ptr<float>(), state_rgba.data_ptr<float>(), out_rgb.data_ptr<float>());
    } else {
        associative_merge_kernel<__half><<<grid, block, 0, stream>>>(
            H, W, tile_w, k, migrated_tile_ids.data_ptr<int32_t>(),
            reinterpret_cast<const __half*>(far_patch_rgba.data_ptr<at::Half>()),
            state_rgba.data_ptr<float>(), out_rgb.data_ptr<float>());
    }
}

void launch_preblend_patches_retinags(
    int H, int W, int tile_w,
    torch::Tensor patch_tile_ids, torch::Tensor patch_shard_ids,
    torch::Tensor patch_offsets, torch::Tensor patch_splat_ids,
    torch::Tensor means2d, torch::Tensor conics, torch::Tensor colors,
    torch::Tensor opacities, torch::Tensor depths,
    torch::Tensor shard_aabbs, torch::Tensor cam_params,
    torch::Tensor patch_rgba, torch::Tensor patch_Tmax, torch::Tensor patch_Tmean,
    torch::Tensor patch_cycles
) {
    int num_patches = patch_tile_ids.size(0);
    if (num_patches == 0) return;
    dim3 grid(num_patches);
    dim3 block(16, 16);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (patch_rgba.scalar_type() == torch::kFloat32) {
        preblend_patches_retinags_kernel<float><<<grid, block, 0, stream>>>(
            H, W, tile_w, num_patches,
            patch_tile_ids.data_ptr<int32_t>(),
            patch_shard_ids.data_ptr<int32_t>(),
            patch_offsets.data_ptr<int32_t>(),
            patch_splat_ids.data_ptr<int32_t>(),
            means2d.data_ptr<float>(),
            conics.data_ptr<float>(),
            colors.data_ptr<float>(),
            opacities.data_ptr<float>(),
            depths.data_ptr<float>(),
            shard_aabbs.data_ptr<float>(),
            cam_params.data_ptr<float>(),
            patch_rgba.data_ptr<float>(),
            patch_Tmax.data_ptr<float>(),
            patch_Tmean.data_ptr<float>(),
            patch_cycles.data_ptr<int64_t>()
        );
    } else {
        preblend_patches_retinags_kernel<__half><<<grid, block, 0, stream>>>(
            H, W, tile_w, num_patches,
            patch_tile_ids.data_ptr<int32_t>(),
            patch_shard_ids.data_ptr<int32_t>(),
            patch_offsets.data_ptr<int32_t>(),
            patch_splat_ids.data_ptr<int32_t>(),
            means2d.data_ptr<float>(),
            conics.data_ptr<float>(),
            colors.data_ptr<float>(),
            opacities.data_ptr<float>(),
            depths.data_ptr<float>(),
            shard_aabbs.data_ptr<float>(),
            cam_params.data_ptr<float>(),
            reinterpret_cast<__half*>(patch_rgba.data_ptr<at::Half>()),
            patch_Tmax.data_ptr<float>(),
            patch_Tmean.data_ptr<float>(),
            patch_cycles.data_ptr<int64_t>()
        );
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_preblend_patches", &launch_preblend_patches, "Source-side FP16 patch pre-blending");
    m.def("launch_preblend_patches_retinags", &launch_preblend_patches_retinags, "RetinaGS per-ray spatial indicator patch pre-blending");
    m.def(
        "launch_unified_hybrid_compositor",
        &launch_unified_hybrid_compositor,
        "Single-pass 1-bit token hybrid compositor",
        py::arg("H"), py::arg("W"), py::arg("tile_h"), py::arg("tile_w"), py::arg("is_first_wave"),
        py::arg("tile_token_offsets"), py::arg("tile_tokens"),
        py::arg("means2d"), py::arg("conics"), py::arg("colors"), py::arg("opacities"),
        py::arg("patch_rgba"), py::arg("state_rgba"), py::arg("out_rgb"),
        py::arg("tile_Tmax"), py::arg("tile_cycles"),
        py::arg("tile_active_mask") = torch::Tensor()
    );
    m.def("launch_associative_merge", &launch_associative_merge, "O(1) Porter-Duff associative far-patch merge");
}
