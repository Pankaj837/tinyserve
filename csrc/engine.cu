// TinyServe: a small inference engine for Qwen2.5-0.5B-Instruct, written from scratch in C++/CUDA.
//
// Weights stay bf16 on the GPU (optionally int8 with one scale per output row); activations and the KV cache are fp32.
// Batch 1: the prompt goes through up to MAXT tokens at a time (tensor-core matrix multiply, tiled attention), then one
// new token per step (matrix-vector kernels, optionally replayed as a CUDA graph). The C API at the bottom is called from Python through ctypes.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <mma.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---- model shape (checked against the file header when loading) ----
constexpr int D = 896, L = 24, H = 14, KVH = 2, HD = 64, FF = 4864, V = 151936;
constexpr int QKV = D + 2 * KVH * HD;  // 1152: q, k and v projections fused
constexpr float EPS = 1e-6f, THETA = 1e6f;
constexpr int HEADER_BYTES = 4096 * 4;
constexpr int MAXT = 128;                // prompt tokens per pass
constexpr int GEMV_GROUP = 16;           // most tokens one matrix-vector call handles (comparison mode)
constexpr int SHM_LIMIT = 96 * 1024;     // shared memory a block may use on sm_86

thread_local std::string g_error;   // one per thread: two engines may fail in two threads at once

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            g_error = std::string(cudaGetErrorString(e_)) + " at line " + std::to_string(__LINE__); \
            return -1;                                                                           \
        }                                                                                        \
    } while (0)

// ---- kernels ----
__global__ void embed_kernel(const __nv_bfloat16* E, const int* tok, float* x) {  // grid.y = token
    int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i < D) x[t * D + i] = __bfloat162float(E[(size_t)tok[t] * D + i]);
}

__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int)(blockDim.x / 32); ++i) t += red[i];
    return t;
}

__device__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float t = -INFINITY;
    for (int i = 0; i < (int)(blockDim.x / 32); ++i) t = fmaxf(t, red[i]);
    return t;
}

__global__ void rmsnorm_kernel(const float* x, const __nv_bfloat16* w, float* out) {  // one block per token
    __shared__ float red[32];
    x += blockIdx.x * D;
    out += blockIdx.x * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[i] * x[i];
    float scale = rsqrtf(block_sum(ss, red) / D + EPS);
    for (int i = threadIdx.x; i < D; i += blockDim.x) out[i] = x[i] * scale * __bfloat162float(w[i]);
}

// y[t,r] = W[r,:] . x[t,:] (+ bias[r]) (+ residual[t,r]) for T tokens; W row-major bf16, one warp per row, 16-byte
// loads, each weight read once for all T tokens. residual may equal y.
constexpr int GEMV_WARPS = 8;
template <int T>
__global__ void gemv_bf16(const __nv_bfloat16* __restrict__ W, const float* __restrict__ x,
                          const __nv_bfloat16* __restrict__ bias, const float* residual, float* y, int rows, int cols) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < T * cols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = blockIdx.x * GEMV_WARPS + warp;
    if (r >= rows) return;
    const uint4* row = reinterpret_cast<const uint4*>(W + (size_t)r * cols);
    float acc[T] = {};
    for (int v = lane; v < cols / 8; v += 32) {
        uint4 pk = __ldg(row + v);
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
        float w[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(h2[k]);
            w[2 * k] = f.x;
            w[2 * k + 1] = f.y;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float* xv = xs + t * cols + v * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[t] += w[k] * xv[k];
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0) {
            if (bias) a += __bfloat162float(bias[r]);
            if (residual) a += residual[t * rows + r];
            y[t * rows + r] = a;
        }
    }
}

// Same with int8 weights and one fp32 scale per row.
template <int T>
__global__ void gemv_int8(const int8_t* __restrict__ W, const float* __restrict__ scale, const float* __restrict__ x,
                          const __nv_bfloat16* __restrict__ bias, const float* residual, float* y, int rows, int cols) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < T * cols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int r = blockIdx.x * GEMV_WARPS + warp;
    if (r >= rows) return;
    const int2* row = reinterpret_cast<const int2*>(W + (size_t)r * cols);  // 8 int8 per load
    float acc[T] = {};
    for (int v = lane; v < cols / 8; v += 32) {
        int2 pk = __ldg(row + v);
        const int8_t* q = reinterpret_cast<const int8_t*>(&pk);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float* xv = xs + t * cols + v * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[t] += q[k] * xv[k];
        }
    }
    float sc = scale[r];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float a = acc[t];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0) {
            a *= sc;
            if (bias) a += __bfloat162float(bias[r]);
            if (residual) a += residual[t * rows + r];
            y[t * rows + r] = a;
        }
    }
}

// Y[m,n] = X[m,:] . W[n,:] (+ bias[n]) (+ residual[m,n]) for M tokens at once: 64 x 64 output tiles, 16-wide K steps
// through shared memory, each of the 256 threads computing a 4 x 4 block in fp32. Weights are bf16, or int8 with a
// per-row scale applied at the end. Used for the prompt, where many tokens share every weight. residual may equal Y.
template <bool INT8>
__global__ void gemm_kernel(const void* __restrict__ W, const float* __restrict__ scale, const float* __restrict__ X,
                            const __nv_bfloat16* __restrict__ bias, const float* residual, float* Y, int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 16;
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];
    int tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < BM * BK; i += 256) {
            int m = i / BK, k = i % BK, gm = m0 + m;
            As[k][m] = gm < M ? X[(size_t)gm * K + k0 + k] : 0.f;
        }
        for (int i = tid; i < BN * BK; i += 256) {
            int n = i / BK, k = i % BK, gn = n0 + n;
            size_t off = (size_t)min(gn, N - 1) * K + k0 + k;
            Bs[k][n] = INT8 ? (float)static_cast<const int8_t*>(W)[off]
                            : __bfloat162float(static_cast<const __nv_bfloat16*>(W)[off]);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float4 a = *reinterpret_cast<const float4*>(&As[k][ty * 4]);
            float4 b = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
            float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int m = m0 + ty * 4 + i, n = n0 + tx * 4 + j;
            if (m >= M || n >= N) continue;
            float v = acc[i][j];
            if (INT8) v *= scale[n];
            if (bias) v += __bfloat162float(bias[n]);
            if (residual) v += residual[(size_t)m * N + n];
            Y[(size_t)m * N + n] = v;
        }
}

// Same product on the tensor cores (bf16 inputs, fp32 sums). Activations are fp32, so split_kernel first turns each
// one into two bf16 numbers, hi = bf16(x) and lo = bf16(x - hi), and W.x = W.hi + W.lo: about 16 bits of the activation
// are kept, close to fp32 accuracy, for twice the tensor-core work. SPLIT = 1 uses only hi (faster, less accurate).
// int8 weights are exact in bf16. Block tile 64 tokens x 128 outputs x 32 inputs, 8 warps of 32 x 32 (2 x 2 fragments
// of 16 x 16); tiles are double-buffered, the next one copied in (cp.async) while the current one is multiplied.
__global__ void split_kernel(const float* x, __nv_bfloat16* hi, __nv_bfloat16* lo, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    __nv_bfloat16 h = __float2bfloat16(x[i]);
    hi[i] = h;
    lo[i] = __float2bfloat16(x[i] - __bfloat162float(h));
}

constexpr int TC_BM = 64, TC_BN = 128, TC_BK = 32, TC_LD = TC_BK + 8;  // +8 bf16 padding against bank conflicts
template <bool INT8, int SPLIT>
__global__ void __launch_bounds__(256) tc_gemm_kernel(const void* __restrict__ W, const float* __restrict__ scale,
                                                      const __nv_bfloat16* __restrict__ Xhi,
                                                      const __nv_bfloat16* __restrict__ Xlo,
                                                      const __nv_bfloat16* __restrict__ bias, const float* residual,
                                                      float* Y, int M, int N, int K) {
    using namespace nvcuda;
    constexpr int BM = TC_BM, BN = TC_BN, BK = TC_BK, LD = TC_LD, STAGE = (SPLIT * TC_BM + TC_BN) * TC_LD;
    __shared__ __align__(128) __nv_bfloat16 sm[2 * STAGE];  // two stages of [A hi | A lo | B]; reused for output
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int wm = warp / 4, wn = warp % 4;  // warp's 32 x 32 piece of the 64 x 128 tile
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    auto load = [&](int stage, int k0) {
        __nv_bfloat16* As = sm + stage * STAGE;
        __nv_bfloat16* Bs = As + SPLIT * BM * LD;
        {  // activations: 64 rows x 32 = 256 groups of 8 bf16 per part, one per thread (rows past M are never stored)
            int m = tid / 4, k = (tid % 4) * 8;
            size_t off = (size_t)min(m0 + m, M - 1) * K + k0 + k;
            __pipeline_memcpy_async(As + m * LD + k, Xhi + off, 16);
            if (SPLIT == 2) __pipeline_memcpy_async(As + BM * LD + m * LD + k, Xlo + off, 16);
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {  // weights: 128 rows x 32 = 512 groups of 8, two per thread
            int i = tid + it * 256, n = i / 4, k = (i % 4) * 8;
            size_t off = (size_t)min(n0 + n, N - 1) * K + k0 + k;
            __nv_bfloat16* dst = Bs + n * LD + k;
            if constexpr (INT8) {
                int2 pk = __ldg(reinterpret_cast<const int2*>(static_cast<const int8_t*>(W) + off));
                const int8_t* q = reinterpret_cast<const int8_t*>(&pk);
                __align__(16) __nv_bfloat16 v[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] = __float2bfloat16((float)q[e]);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(v);
            } else {
                __pipeline_memcpy_async(dst, static_cast<const __nv_bfloat16*>(W) + off, 16);
            }
        }
        __pipeline_commit();
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
    int steps = K / BK;
    load(0, 0);
    for (int s = 0; s < steps; ++s) {
        if (s + 1 < steps) {
            load((s + 1) % 2, (s + 1) * BK);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        const __nv_bfloat16* As = sm + (s % 2) * STAGE;
        const __nv_bfloat16* Bs = As + SPLIT * BM * LD;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], Bs + (wn * 32 + j * 16) * LD + kk, LD);
#pragma unroll
            for (int p = 0; p < SPLIT; ++p)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::load_matrix_sync(a, As + p * BM * LD + (wm * 32 + i * 16) * LD + kk, LD);
#pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a, b[j], acc[i][j]);
                }
        }
        __syncthreads();  // this stage is overwritten by the load two steps later (or by the output below)
    }
    float* Cs = reinterpret_cast<float*>(sm) + warp * 256;  // 8 warps x 16 x 16 fp32 = 8 KB, fits in stage 0
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {  // through shared memory so the bias, scale and residual can be added per element
            wmma::store_matrix_sync(Cs, acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                int m = m0 + wm * 32 + i * 16 + e / 16, n = n0 + wn * 32 + j * 16 + e % 16;
                if (m >= M || n >= N) continue;
                float v = Cs[e];
                if (INT8) v *= scale[n];
                if (bias) v += __bfloat162float(bias[n]);
                if (residual) v += residual[(size_t)m * N + n];
                Y[(size_t)m * N + n] = v;
            }
            __syncwarp();
        }
}

// Rotary position embedding (rotate-half form) on q and k, then copy k and v into the cache.
__global__ void rope_store_kernel(float* qkv, const float* cos_t, const float* sin_t, const int* pos_p, float* kc,
                                  float* vc) {  // one block per token
    int pos = *pos_p + blockIdx.x;
    qkv += blockIdx.x * QKV;
    int p = threadIdx.x;  // one (head, i) pair, i < HD/2
    if (p < (H + KVH) * HD / 2) {
        int head = p / (HD / 2), i = p % (HD / 2);
        float* v = qkv + head * HD;  // q heads then k heads are contiguous
        float c = cos_t[pos * (HD / 2) + i], s = sin_t[pos * (HD / 2) + i];
        float x1 = v[i], x2 = v[i + HD / 2];
        v[i] = x1 * c - x2 * s;
        v[i + HD / 2] = x2 * c + x1 * s;
    }
    __syncthreads();  // k is rotated before it is stored
    for (int j = threadIdx.x; j < KVH * HD; j += blockDim.x) {
        kc[(size_t)pos * KVH * HD + j] = qkv[D + j];
        vc[(size_t)pos * KVH * HD + j] = qkv[D + KVH * HD + j];
    }
}

// Causal attention for the prompt: one block per (KV head, 8 prompt tokens), so the 7 query heads that share a KV head
// and 8 neighbouring tokens (56 query rows) read each cached key and value once, in tiles of 32 through shared memory,
// with a running softmax (the maximum and the sum are updated per tile). 4 threads per query row; each owns 8 of the
// tile's scores and 16 of the 64 output dimensions. All fp32.
constexpr int PA_T = 8, PA_ROWS = PA_T * (H / KVH), PA_KT = 32, PA_THREADS = PA_ROWS * 4;
__global__ void __launch_bounds__(PA_THREADS) prompt_attention_kernel(const float* qkv, const float* kc, const float* vc,
                                                                      const int* pos_p, float* out, int ntok) {
    __shared__ float Q[PA_ROWS][HD + 1];
    __shared__ float Ks[PA_KT][HD + 1];
    __shared__ float Vs[PA_KT][HD];
    __shared__ float P[PA_ROWS][PA_KT + 1];
    int kvh = blockIdx.x, t0 = blockIdx.y * PA_T, tid = threadIdx.x;
    int r = tid / 4, sub = tid % 4;
    int t = t0 + r / (H / KVH), hq = kvh * (H / KVH) + r % (H / KVH);
    int base = *pos_p, last = base + min(t0 + PA_T, ntok) - 1;  // last key any row of this block needs
    int pos = base + min(t, ntok - 1);
    for (int i = tid; i < PA_ROWS * HD; i += PA_THREADS) {
        int rr = i / HD, d = i % HD, tt = min(t0 + rr / (H / KVH), ntok - 1), hh = kvh * (H / KVH) + rr % (H / KVH);
        Q[rr][d] = qkv[(size_t)tt * QKV + hh * HD + d] * 0.125f;  // 1 / sqrt(HD)
    }
    float acc[HD / 4] = {}, mx = -INFINITY, l = 0.f;
    for (int k0 = 0; k0 <= last; k0 += PA_KT) {
        __syncthreads();
        for (int i = tid; i < PA_KT * HD; i += PA_THREADS) {
            int j = i / HD, d = i % HD, kp = min(k0 + j, last);
            Ks[j][d] = kc[(size_t)kp * KVH * HD + kvh * HD + d];
            Vs[j][d] = vc[(size_t)kp * KVH * HD + kvh * HD + d];
        }
        __syncthreads();
        float sc[PA_KT / 4], tmax = -INFINITY;
#pragma unroll
        for (int jj = 0; jj < PA_KT / 4; ++jj) {
            int j = sub * (PA_KT / 4) + jj;
            float v = 0.f;
#pragma unroll 16
            for (int d = 0; d < HD; ++d) v += Q[r][d] * Ks[j][d];
            sc[jj] = k0 + j <= pos ? v : -INFINITY;
            tmax = fmaxf(tmax, sc[jj]);
        }
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, 1));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffff, tmax, 2));
        float mnew = fmaxf(mx, tmax), corr = expf(mx - mnew), psum = 0.f;  // key 0 is always visible, so mnew is finite
#pragma unroll
        for (int jj = 0; jj < PA_KT / 4; ++jj) {
            float e = expf(sc[jj] - mnew);
            P[r][sub * (PA_KT / 4) + jj] = e;
            psum += e;
        }
        psum += __shfl_xor_sync(0xffffffff, psum, 1);
        psum += __shfl_xor_sync(0xffffffff, psum, 2);
        l = l * corr + psum;
        mx = mnew;
        __syncwarp();
#pragma unroll
        for (int i = 0; i < HD / 4; ++i) acc[i] *= corr;
        for (int j = 0; j < PA_KT; ++j) {
            float pj = P[r][j];
#pragma unroll
            for (int i = 0; i < HD / 4; ++i) acc[i] += pj * Vs[j][sub + 4 * i];
        }
    }
    if (t < ntok) {
#pragma unroll
        for (int i = 0; i < HD / 4; ++i) out[(size_t)t * D + hq * HD + sub + 4 * i] = acc[i] / l;
    }
}

// Attention for one new token, split over the cache ("split-K"): one block per (KV head, 64 cached positions), so a
// long cache is spread over many blocks. Each block loads its 64 keys and values once (coalesced) for the 7 query heads
// that share them, and writes an unnormalised partial result with its maximum and sum; decode_combine_kernel merges
// the parts. Blocks past the current position exit at once, so the grid can stay fixed inside the CUDA graph.
constexpr int DA_CH = 64, DA_G = H / KVH;
__global__ void __launch_bounds__(256) decode_attention_kernel(const float* qkv, const float* kc, const float* vc,
                                                              const int* pos_p, float* part) {
    __shared__ float Q[DA_G][HD];
    __shared__ float Ks[DA_CH][HD + 1];
    __shared__ float Vs[DA_CH][HD];
    __shared__ float P[DA_G][DA_CH];
    int pos = *pos_p, kvh = blockIdx.x, c = blockIdx.y, k0 = c * DA_CH, tid = threadIdx.x;
    if (k0 > pos) return;
    int n = min(DA_CH, pos - k0 + 1);
    for (int i = tid; i < DA_G * HD; i += 256) Q[i / HD][i % HD] = qkv[(kvh * DA_G + i / HD) * HD + i % HD] * 0.125f;
    for (int i = tid; i < n * HD; i += 256) {
        size_t off = (size_t)(k0 + i / HD) * KVH * HD + kvh * HD + i % HD;
        Ks[i / HD][i % HD] = kc[off];
        Vs[i / HD][i % HD] = vc[off];
    }
    __syncthreads();
    int w = tid / 32, lane = tid % 32;
    if (w < DA_G) {  // warp w: query head kvh * 7 + w; lane: keys lane and lane + 32
        float sc[2], mx = -INFINITY;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            int j = lane + 32 * u;
            float v = -INFINITY;
            if (j < n) {
                v = 0.f;
#pragma unroll 16
                for (int d = 0; d < HD; ++d) v += Q[w][d] * Ks[j][d];
            }
            sc[u] = v;
            mx = fmaxf(mx, v);
        }
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        float sum = 0.f;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            float e = expf(sc[u] - mx);  // exp(-inf) = 0 for keys past the end
            P[w][lane + 32 * u] = e;
            sum += e;
        }
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        __syncwarp();
        float o0 = 0.f, o1 = 0.f;
        for (int j = 0; j < n; ++j) {
            float pj = P[w][j];
            o0 += pj * Vs[j][lane];
            o1 += pj * Vs[j][lane + 32];
        }
        float* dst = part + ((size_t)(kvh * DA_G + w) * gridDim.y + c) * (HD + 2);
        dst[lane] = o0;
        dst[lane + 32] = o1;
        if (lane == 0) {
            dst[HD] = mx;
            dst[HD + 1] = sum;
        }
    }
}

// Merges the parts of decode_attention_kernel: one block per query head, one thread per dimension.
__global__ void decode_combine_kernel(const float* part, const int* pos_p, float* out, int nch) {
    int h = blockIdx.x, d = threadIdx.x, used = *pos_p / DA_CH + 1;
    const float* p = part + (size_t)h * nch * (HD + 2);
    float mx = -INFINITY;
    for (int c = 0; c < used; ++c) mx = fmaxf(mx, p[c * (HD + 2) + HD]);
    float num = 0.f, den = 0.f;
    for (int c = 0; c < used; ++c) {
        float f = expf(p[c * (HD + 2) + HD] - mx);
        num += f * p[c * (HD + 2) + d];
        den += f * p[c * (HD + 2) + HD + 1];
    }
    out[h * HD + d] = num / den;
}

// Causal attention: one block per (query head, token); grouped-query, 7 query heads share a KV head. Token t sits at
// position *pos_p + t and sees the cache up to and including itself.
__global__ void attention_kernel(const float* qkv, const float* kc, const float* vc, const int* pos_p, float* out) {
    extern __shared__ float sm[];
    int pos = *pos_p + blockIdx.y;
    qkv += blockIdx.y * QKV;
    out += blockIdx.y * D;
    float* q = sm;              // HD
    float* red = sm + HD;       // 32
    float* part = red + 32;     // 4 * HD
    float* sc = part + 4 * HD;  // pos + 1
    int h = blockIdx.x, kvh = h / (H / KVH), tid = threadIdx.x;
    if (tid < HD) q[tid] = qkv[h * HD + tid];
    __syncthreads();
    float m = -INFINITY;
    for (int t = tid; t <= pos; t += blockDim.x) {
        const float* k = kc + (size_t)t * KVH * HD + kvh * HD;
        float s = 0.f;
#pragma unroll 16
        for (int d = 0; d < HD; ++d) s += q[d] * k[d];
        s *= 0.125f;  // 1 / sqrt(HD)
        sc[t] = s;
        m = fmaxf(m, s);
    }
    m = block_max(m, red);
    float sum = 0.f;
    for (int t = tid; t <= pos; t += blockDim.x) {
        float e = expf(sc[t] - m);
        sc[t] = e;
        sum += e;
    }
    sum = block_sum(sum, red);
    __syncthreads();
    int d = tid % HD, g = tid / HD, groups = blockDim.x / HD;
    float acc = 0.f;
    for (int t = g; t <= pos; t += groups) acc += sc[t] * vc[(size_t)t * KVH * HD + kvh * HD + d];
    part[g * HD + d] = acc;
    __syncthreads();
    if (tid < HD) {
        float o = 0.f;
        for (int i = 0; i < groups; ++i) o += part[i * HD + tid];
        out[h * HD + tid] = o / sum;
    }
}

__global__ void swiglu_kernel(const float* gu, float* act, int ntok) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ntok * FF) {
        int t = i / FF, j = i % FF;
        float g = gu[t * 2 * FF + j];
        act[i] = g / (1.f + expf(-g)) * gu[t * 2 * FF + FF + j];
    }
}

// Index of the largest logit (the first one on ties, like torch.argmax); also advances the position counter.
__global__ void argmax_kernel(const float* x, int n, int* out, int* pos_p) {
    __shared__ float bv[1024];
    __shared__ int bi[1024];
    float best = -INFINITY;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (x[i] > best) best = x[i], idx = i;
    bv[threadIdx.x] = best;
    bi[threadIdx.x] = idx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float ov = bv[threadIdx.x + s];
            int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) bv[threadIdx.x] = ov, bi[threadIdx.x] = oi;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *out = bi[0];
        if (pos_p) *pos_p += 1;
    }
}

// ---- model ----
struct Mat {  // a weight matrix in bf16, or int8 + per-row scale
    const __nv_bfloat16* bf = nullptr;
    const int8_t* q = nullptr;
    const float* scale = nullptr;
    int rows = 0, cols = 0;
};

struct Layer {
    const __nv_bfloat16 *attn_norm, *qkv_bias, *mlp_norm;
    Mat qkv, o, gate_up, down;
};

struct Model {
    void* weights = nullptr;
    std::vector<void*> extra;  // int8 copies and scales
    const __nv_bfloat16 *embed = nullptr, *final_norm = nullptr;
    Mat lm_head;
    Layer layer[L];
    int max_seq = 0;
    bool int8 = false;
    int chunk = MAXT;  // prompt tokens per pass (1 = one at a time)
    // prompt kernel: 0 grouped matrix-vector, 1 tiled fp32, 2 tensor cores with split activations, 3 tensor cores bf16
    int prompt_kernel = 2;
    bool split_decode = true;  // new-token attention split over the cache (false: one block per head, for comparison)
    float* att_part = nullptr;  // partial results of the split attention
    float *x = nullptr, *xn = nullptr, *qkv = nullptr, *att = nullptr, *gu = nullptr, *act = nullptr, *logits = nullptr,
          *kc = nullptr, *vc = nullptr, *cos_t = nullptr, *sin_t = nullptr;
    int *tok = nullptr, *pos = nullptr;
    __nv_bfloat16* xsplit = nullptr;  // prompt activations split into bf16 hi and lo, for the tensor-core kernel
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
};

template <int T>
void gemv_t(Model& m, const Mat& W, const float* x, const __nv_bfloat16* bias, const float* residual, float* y) {
    int blocks = (W.rows + GEMV_WARPS - 1) / GEMV_WARPS;
    size_t shm = (size_t)T * W.cols * sizeof(float);
    if (W.q)
        gemv_int8<T><<<blocks, GEMV_WARPS * 32, shm, m.stream>>>(W.q, W.scale, x, bias, residual, y, W.rows, W.cols);
    else
        gemv_bf16<T><<<blocks, GEMV_WARPS * 32, shm, m.stream>>>(W.bf, x, bias, residual, y, W.rows, W.cols);
}

// y = x W^T for ntok tokens, in groups as large as shared memory allows (16 for 896 inputs, 4 for 4864).
void gemv(Model& m, const Mat& W, const float* x, const __nv_bfloat16* bias, const float* residual, float* y, int ntok) {
    if (ntok > 1 && m.prompt_kernel >= 2 && W.cols % 32 == 0) {
        dim3 grid((W.rows + 127) / 128, (ntok + 63) / 64);
        const void* w = W.q ? (const void*)W.q : (const void*)W.bf;
        int n = ntok * W.cols;
        __nv_bfloat16 *hi = m.xsplit, *lo = m.xsplit + MAXT * FF;
        split_kernel<<<(n + 255) / 256, 256, 0, m.stream>>>(x, hi, lo, n);
        if (m.prompt_kernel == 2) {
            if (W.q) tc_gemm_kernel<true, 2><<<grid, 256, 0, m.stream>>>(w, W.scale, hi, lo, bias, residual, y, ntok, W.rows, W.cols);
            else tc_gemm_kernel<false, 2><<<grid, 256, 0, m.stream>>>(w, nullptr, hi, lo, bias, residual, y, ntok, W.rows, W.cols);
        } else {
            if (W.q) tc_gemm_kernel<true, 1><<<grid, 256, 0, m.stream>>>(w, W.scale, hi, lo, bias, residual, y, ntok, W.rows, W.cols);
            else tc_gemm_kernel<false, 1><<<grid, 256, 0, m.stream>>>(w, nullptr, hi, lo, bias, residual, y, ntok, W.rows, W.cols);
        }
        return;
    }
    if (ntok > 1 && m.prompt_kernel >= 1) {
        dim3 grid((W.rows + 63) / 64, (ntok + 63) / 64);
        if (W.q)
            gemm_kernel<true><<<grid, 256, 0, m.stream>>>(W.q, W.scale, x, bias, residual, y, ntok, W.rows, W.cols);
        else
            gemm_kernel<false><<<grid, 256, 0, m.stream>>>(W.bf, nullptr, x, bias, residual, y, ntok, W.rows, W.cols);
        return;
    }
    int most = SHM_LIMIT / (W.cols * (int)sizeof(float));
    for (int t = 0; t < ntok;) {
        int left = ntok - t, k = 1;
        while (k * 2 <= left && k * 2 <= most && k * 2 <= GEMV_GROUP) k *= 2;
        const float* xr = x + (size_t)t * W.cols;
        const float* rr = residual ? residual + (size_t)t * W.rows : nullptr;
        float* yr = y + (size_t)t * W.rows;
        switch (k) {
            case 1: gemv_t<1>(m, W, xr, bias, rr, yr); break;
            case 2: gemv_t<2>(m, W, xr, bias, rr, yr); break;
            case 4: gemv_t<4>(m, W, xr, bias, rr, yr); break;
            case 8: gemv_t<8>(m, W, xr, bias, rr, yr); break;
            default: gemv_t<16>(m, W, xr, bias, rr, yr); break;
        }
        t += k;
    }
}

template <int T>
int allow_shared() {
    CK(cudaFuncSetAttribute(gemv_bf16<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, SHM_LIMIT));
    CK(cudaFuncSetAttribute(gemv_int8<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, SHM_LIMIT));
    return 0;
}

// One pass for ntok tokens (in m.tok) at positions m.pos .. m.pos + ntok - 1; leaves the logits of the last one.
// If layers_out is given (ntok must be 1), copies the residual stream after every layer there (L * D floats).
int step(Model& m, int ntok, float* layers_out) {
    cudaStream_t s = m.stream;
    embed_kernel<<<dim3((D + 255) / 256, ntok), 256, 0, s>>>(m.embed, m.tok, m.x);
    size_t kv_layer = (size_t)m.max_seq * KVH * HD;
    size_t att_shm = (HD + 32 + 4 * HD + m.max_seq) * sizeof(float);
    for (int l = 0; l < L; ++l) {
        const Layer& ly = m.layer[l];
        rmsnorm_kernel<<<ntok, 256, 0, s>>>(m.x, ly.attn_norm, m.xn);
        gemv(m, ly.qkv, m.xn, ly.qkv_bias, nullptr, m.qkv, ntok);
        rope_store_kernel<<<ntok, (H + KVH) * HD / 2, 0, s>>>(m.qkv, m.cos_t, m.sin_t, m.pos, m.kc + l * kv_layer,
                                                              m.vc + l * kv_layer);
        if (ntok == 1 && m.split_decode) {
            int nch = (m.max_seq + DA_CH - 1) / DA_CH;
            decode_attention_kernel<<<dim3(KVH, nch), 256, 0, s>>>(m.qkv, m.kc + l * kv_layer, m.vc + l * kv_layer,
                                                                   m.pos, m.att_part);
            decode_combine_kernel<<<H, HD, 0, s>>>(m.att_part, m.pos, m.att, nch);
        } else if (ntok > 1 && m.prompt_kernel >= 2)
            prompt_attention_kernel<<<dim3(KVH, (ntok + PA_T - 1) / PA_T), PA_THREADS, 0, s>>>(
                m.qkv, m.kc + l * kv_layer, m.vc + l * kv_layer, m.pos, m.att, ntok);
        else
            attention_kernel<<<dim3(H, ntok), 256, att_shm, s>>>(m.qkv, m.kc + l * kv_layer, m.vc + l * kv_layer,
                                                                 m.pos, m.att);
        gemv(m, ly.o, m.att, nullptr, m.x, m.x, ntok);
        rmsnorm_kernel<<<ntok, 256, 0, s>>>(m.x, ly.mlp_norm, m.xn);
        gemv(m, ly.gate_up, m.xn, nullptr, nullptr, m.gu, ntok);
        swiglu_kernel<<<(ntok * FF + 255) / 256, 256, 0, s>>>(m.gu, m.act, ntok);
        gemv(m, ly.down, m.act, nullptr, m.x, m.x, ntok);
        if (layers_out) CK(cudaMemcpyAsync(layers_out + l * D, m.x, D * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    rmsnorm_kernel<<<1, 256, 0, s>>>(m.x + (size_t)(ntok - 1) * D, m.final_norm, m.xn);
    gemv(m, m.lm_head, m.xn, nullptr, nullptr, m.logits, 1);
    CK(cudaGetLastError());
    return 0;
}

int quantize(Model& m, Mat& W) {  // bf16 -> int8 with a symmetric per-row scale, done on the host once
    size_t n = (size_t)W.rows * W.cols;
    std::vector<uint16_t> raw(n);
    CK(cudaMemcpy(raw.data(), W.bf, n * 2, cudaMemcpyDeviceToHost));
    std::vector<int8_t> q(n);
    std::vector<float> sc(W.rows);
    for (int r = 0; r < W.rows; ++r) {
        float amax = 0.f;
        std::vector<float> row(W.cols);
        for (int c = 0; c < W.cols; ++c) {
            uint32_t bits = (uint32_t)raw[(size_t)r * W.cols + c] << 16;
            float f;
            std::memcpy(&f, &bits, 4);
            row[c] = f;
            amax = std::fmax(amax, std::fabs(f));
        }
        float s = amax > 0 ? amax / 127.f : 1.f;
        sc[r] = s;
        for (int c = 0; c < W.cols; ++c) q[(size_t)r * W.cols + c] = (int8_t)std::lrintf(row[c] / s);
    }
    void *dq, *ds;
    CK(cudaMalloc(&dq, n));
    m.extra.push_back(dq);  // recorded at once, so a later failure still frees it
    CK(cudaMalloc(&ds, W.rows * sizeof(float)));
    m.extra.push_back(ds);
    CK(cudaMemcpy(dq, q.data(), n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, sc.data(), W.rows * sizeof(float), cudaMemcpyHostToDevice));
    W.q = (const int8_t*)dq;
    W.scale = (const float*)ds;
    return 0;
}

int load(Model& m, const char* path, int max_seq, bool int8) {
    if (max_seq < 1) return g_error = "max_seq must be at least 1", -1;
    FILE* f = std::fopen(path, "rb");
    if (!f) return g_error = std::string("cannot open ") + path, -1;
    std::vector<char> header(HEADER_BYTES);
    if (std::fread(header.data(), 1, HEADER_BYTES, f) != (size_t)HEADER_BYTES) return std::fclose(f), g_error = "short header", -1;
    std::istringstream in(std::string(header.data(), strnlen(header.data(), HEADER_BYTES)));
    std::string magic;
    int version, n;
    in >> magic >> version >> n;
    if (magic != "TINYSERVE" || version != 1) return std::fclose(f), g_error = "not a TinyServe file", -1;
    struct T { std::vector<int> shape; size_t off, bytes; };
    std::map<std::string, T> ts;
    size_t total = 0;
    for (int i = 0; i < n; ++i) {
        std::string name, dtype;
        int ndim;
        T t;
        in >> name >> dtype >> ndim;
        t.shape.resize(ndim);
        for (int& d : t.shape) in >> d;
        in >> t.off >> t.bytes;
        if (dtype != "bf16") return std::fclose(f), g_error = "unexpected dtype for " + name, -1;
        ts[name] = t;
        total = std::max(total, t.off + t.bytes);
    }
    std::vector<char> host(total);
    if (std::fread(host.data(), 1, total, f) != total) return std::fclose(f), g_error = "file shorter than its header says", -1;
    std::fclose(f);
    CK(cudaMalloc(&m.weights, total));
    CK(cudaMemcpy(m.weights, host.data(), total, cudaMemcpyHostToDevice));
    auto get = [&](const std::string& name, std::vector<int> shape) -> const __nv_bfloat16* {
        auto it = ts.find(name);
        if (it == ts.end() || it->second.shape != shape) return nullptr;
        return (const __nv_bfloat16*)((char*)m.weights + it->second.off);
    };
    auto mat = [&](const std::string& name, int rows, int cols, Mat& M) {
        M.bf = get(name, {rows, cols});
        M.rows = rows;
        M.cols = cols;
        return M.bf != nullptr;
    };
    m.embed = get("embed", {V, D});
    m.final_norm = get("final_norm", {D});
    bool ok = m.embed && m.final_norm;
    m.lm_head.bf = m.embed;  // tied embeddings
    m.lm_head.rows = V;
    m.lm_head.cols = D;
    for (int l = 0; l < L && ok; ++l) {
        std::string p = "l" + std::to_string(l) + ".";
        Layer& ly = m.layer[l];
        ly.attn_norm = get(p + "attn_norm", {D});
        ly.mlp_norm = get(p + "mlp_norm", {D});
        ly.qkv_bias = get(p + "qkv_bias", {QKV});
        ok = ly.attn_norm && ly.mlp_norm && ly.qkv_bias && mat(p + "qkv", QKV, D, ly.qkv) && mat(p + "o", D, D, ly.o) &&
             mat(p + "gate_up", 2 * FF, D, ly.gate_up) && mat(p + "down", D, FF, ly.down);
    }
    if (!ok) return g_error = "missing tensor or wrong shape in the weight file", -1;
    m.int8 = int8;
    if (int8) {
        for (int l = 0; l < L; ++l)
            for (Mat* W : {&m.layer[l].qkv, &m.layer[l].o, &m.layer[l].gate_up, &m.layer[l].down})
                if (quantize(m, *W)) return -1;
        if (quantize(m, m.lm_head)) return -1;
    }
    m.max_seq = max_seq;
    CK(cudaStreamCreate(&m.stream));
    float** bufs[] = {&m.x, &m.xn, &m.qkv, &m.att, &m.gu, &m.act, &m.logits};
    size_t sizes[] = {MAXT * D, MAXT * D, MAXT * QKV, MAXT * D, MAXT * 2 * FF, MAXT * FF, V};
    for (int i = 0; i < 7; ++i) CK(cudaMalloc(bufs[i], sizes[i] * sizeof(float)));
    size_t kv = (size_t)L * max_seq * KVH * HD * sizeof(float);
    CK(cudaMalloc(&m.kc, kv));
    CK(cudaMalloc(&m.vc, kv));
    CK(cudaMalloc(&m.tok, MAXT * sizeof(int)));
    CK(cudaMalloc(&m.xsplit, 2 * (size_t)MAXT * FF * sizeof(__nv_bfloat16)));
    m.extra.push_back(m.xsplit);
    CK(cudaMalloc(&m.att_part, (size_t)H * ((max_seq + DA_CH - 1) / DA_CH) * (HD + 2) * sizeof(float)));
    m.extra.push_back(m.att_part);
    CK(cudaMalloc(&m.pos, sizeof(int)));
    // rotary tables, computed like the reference: fp32 inverse frequencies times fp32 position
    std::vector<float> c((size_t)max_seq * HD / 2), s(c.size());
    for (int p = 0; p < max_seq; ++p)
        for (int i = 0; i < HD / 2; ++i) {
            float inv = 1.0f / std::pow(THETA, (float)(2 * i) / HD);
            float a = (float)p * inv;
            c[(size_t)p * HD / 2 + i] = (float)std::cos((double)a);
            s[(size_t)p * HD / 2 + i] = (float)std::sin((double)a);
        }
    CK(cudaMalloc(&m.cos_t, c.size() * sizeof(float)));
    CK(cudaMalloc(&m.sin_t, s.size() * sizeof(float)));
    CK(cudaMemcpy(m.cos_t, c.data(), c.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(m.sin_t, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice));
    size_t att_shm = (HD + 32 + 4 * HD + max_seq) * sizeof(float);
    if (att_shm > 48 * 1024) CK(cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)att_shm));
    if (allow_shared<1>() || allow_shared<2>() || allow_shared<4>() || allow_shared<8>() || allow_shared<16>()) return -1;
    return 0;
}

}  // namespace

struct Events {
    cudaEvent_t e[3] = {nullptr, nullptr, nullptr};
    ~Events() {
        for (cudaEvent_t x : e)
            if (x) cudaEventDestroy(x);
    }
};

// ---- C API ----
extern "C" {
void ts_free(void* h);


const char* ts_error() { return g_error.c_str(); }

void* ts_load(const char* path, int max_seq, int int8) {
    Model* m = new Model();
    if (load(*m, path, max_seq, int8 != 0)) {
        std::string err = g_error;
        ts_free(m);  // frees whatever GPU memory was taken before the failure
        g_error = err;
        return nullptr;
    }
    return m;
}

// One step at an explicit position (no CUDA graph). logits_out: V floats or null; layers_out: L*D floats or null.
int ts_forward(void* h, int token, int pos, float* logits_out, float* layers_out) {
    if (!h) return g_error = "engine is not loaded", -1;
    Model& m = *(Model*)h;
    if (pos < 0 || pos >= m.max_seq) return g_error = "position outside the cache", -1;
    if (token < 0 || token >= V) return g_error = "token id outside the vocabulary", -1;
    CK(cudaMemcpyAsync(m.tok, &token, sizeof(int), cudaMemcpyHostToDevice, m.stream));
    CK(cudaMemcpyAsync(m.pos, &pos, sizeof(int), cudaMemcpyHostToDevice, m.stream));
    if (step(m, 1, layers_out)) return -1;
    if (logits_out) CK(cudaMemcpyAsync(logits_out, m.logits, V * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
    CK(cudaStreamSynchronize(m.stream));
    return 0;
}

// Greedy generation; stops after eos or eos2. The prompt goes through `chunk` tokens per pass; each new token is the argmax. With use_graph, the
// whole decode step (all kernels + argmax) is recorded once as a CUDA graph and replayed.
// timings_ms[0] = prompt time, timings_ms[1] = time for the new tokens. Returns the number of new tokens.
int ts_generate(void* h, const int* prompt, int n_prompt, int max_new, int eos, int eos2, int use_graph, int* out,
                float* timings_ms) {
    if (!h) return g_error = "engine is not loaded", -1;
    Model& m = *(Model*)h;
    if (n_prompt < 1) return g_error = "the prompt is empty", -1;
    if (max_new < 0) return g_error = "max_new must be 0 or more", -1;
    if (max_new > m.max_seq - n_prompt)  // written as a subtraction: the sum could overflow an int
        return g_error = "prompt + new tokens exceed the cache", -1;
    for (int i = 0; i < n_prompt; ++i)  // an id past the vocabulary would read outside the embedding table
        if (prompt[i] < 0 || prompt[i] >= V) return g_error = "token id outside the vocabulary", -1;
    Events ev;  // destroyed on every return path
    cudaEvent_t &e0 = ev.e[0], &e1 = ev.e[1], &e2 = ev.e[2];
    for (cudaEvent_t& e : ev.e) CK(cudaEventCreate(&e));
    CK(cudaEventRecord(e0, m.stream));
    for (int p = 0; p < n_prompt; p += m.chunk) {
        int k = std::min(m.chunk, n_prompt - p);
        CK(cudaMemcpyAsync(m.tok, &prompt[p], k * sizeof(int), cudaMemcpyHostToDevice, m.stream));
        CK(cudaMemcpyAsync(m.pos, &p, sizeof(int), cudaMemcpyHostToDevice, m.stream));
        if (step(m, k, nullptr)) return -1;
    }
    // first new token; pos becomes n_prompt
    int last = n_prompt - 1;
    CK(cudaMemcpyAsync(m.pos, &last, sizeof(int), cudaMemcpyHostToDevice, m.stream));
    argmax_kernel<<<1, 1024, 0, m.stream>>>(m.logits, V, m.tok, m.pos);
    CK(cudaEventRecord(e1, m.stream));
    if (use_graph && !m.graph_exec) {
        CK(cudaStreamBeginCapture(m.stream, cudaStreamCaptureModeThreadLocal));
        step(m, 1, nullptr);
        argmax_kernel<<<1, 1024, 0, m.stream>>>(m.logits, V, m.tok, m.pos);
        CK(cudaStreamEndCapture(m.stream, &m.graph));
        CK(cudaGraphInstantiate(&m.graph_exec, m.graph, 0));
    }
    int n = 0;
    for (; n < max_new; ++n) {
        CK(cudaMemcpyAsync(&out[n], m.tok, sizeof(int), cudaMemcpyDeviceToHost, m.stream));
        CK(cudaStreamSynchronize(m.stream));
        if (out[n] == eos || out[n] == eos2) {
            ++n;
            break;
        }
        if (n + 1 == max_new) {
            ++n;
            break;
        }
        if (use_graph) {
            CK(cudaGraphLaunch(m.graph_exec, m.stream));
        } else {
            if (step(m, 1, nullptr)) return -1;
            argmax_kernel<<<1, 1024, 0, m.stream>>>(m.logits, V, m.tok, m.pos);
        }
    }
    CK(cudaEventRecord(e2, m.stream));
    CK(cudaEventSynchronize(e2));
    CK(cudaEventElapsedTime(&timings_ms[0], e0, e1));
    CK(cudaEventElapsedTime(&timings_ms[1], e1, e2));
    return n;
}

// Kernel for the prompt: 0 grouped matrix-vector, 1 tiled fp32, 2 tensor cores with split activations (default),
// 3 tensor cores with bf16 activations. 0, 1 and 3 are kept for comparison.
int ts_set_prompt_kernel(void* h, int k) {
    if (k < 0 || k > 3) return g_error = "prompt kernel must be 0..3", -1;
    ((Model*)h)->prompt_kernel = k;
    return 0;
}

// New-token attention split over the cache (1, default) or one block per head (0), for comparison.
int ts_set_split_decode(void* h, int on) {
    Model* m = (Model*)h;
    m->split_decode = on != 0;
    if (m->graph_exec) cudaGraphExecDestroy(m->graph_exec), m->graph_exec = nullptr;  // re-record with the new kernels
    if (m->graph) cudaGraphDestroy(m->graph), m->graph = nullptr;
    return 0;
}

// Prompt tokens per pass, 1..128 (1 = one at a time, for comparison).
int ts_set_chunk(void* h, int n) {
    if (n < 1 || n > MAXT) return g_error = "chunk must be 1..128", -1;
    ((Model*)h)->chunk = n;
    return 0;
}

void ts_free(void* h) {
    Model* m = (Model*)h;
    if (!m) return;
    if (m->graph_exec) cudaGraphExecDestroy(m->graph_exec);
    if (m->graph) cudaGraphDestroy(m->graph);
    for (void* p : m->extra) cudaFree(p);
    for (void* p : {(void*)m->x, (void*)m->xn, (void*)m->qkv, (void*)m->att, (void*)m->gu, (void*)m->act,
                    (void*)m->logits, (void*)m->kc, (void*)m->vc, (void*)m->cos_t, (void*)m->sin_t, (void*)m->tok,
                    (void*)m->pos, m->weights})
        cudaFree(p);
    if (m->stream) cudaStreamDestroy(m->stream);
    delete m;
}
}
