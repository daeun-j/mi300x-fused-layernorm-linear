// Denominator kernels for LayerNorm+Linear and RMSNorm+Linear fusion.
// FP32 + FP16 only (ROCm HIP has no packed bfloat162 type).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cmath>

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define __shfl_down_sync(mask, val, offset) __shfl_down(val, offset)
#else
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

constexpr int BLOCK_SIZE = 256;
constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE_512 = 512;

// ============================================================================
// Reductions
// ============================================================================
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    return val;
}

template <int BS>
__device__ float block_reduce_sum_t(float val, float* smem) {
    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp_id] = val;
    __syncthreads();
    constexpr int NW = BS / WARP_SIZE;
    if (warp_id == 0) {
        val = (lane < NW) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
    }
    __syncthreads();
    return val;
}

// ============================================================================
// V0: compute_denominator — returns ||x - mean(x)||_2 per row
// ============================================================================

// FP32
__global__ void denominator_fp32_kernel(
    const float* __restrict__ x, float* __restrict__ output,
    int rows, int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* rp = x + row * cols;
    __shared__ float smem[BLOCK_SIZE / WARP_SIZE];

    float s = 0.0f;
    int vc = cols / 4, rem = cols % 4;
    const float4* rp4 = reinterpret_cast<const float4*>(rp);
    for (int i = threadIdx.x; i < vc; i += BLOCK_SIZE) {
        float4 v = rp4[i]; s += v.x + v.y + v.z + v.w;
    }
    for (int i = threadIdx.x; i < rem; i += BLOCK_SIZE) s += rp[vc*4 + i];
    float total = block_reduce_sum_t<BLOCK_SIZE>(s, smem);

    __shared__ float mu;
    if (threadIdx.x == 0) mu = total / (float)cols;
    __syncthreads();

    float sq = 0.0f;
    for (int i = threadIdx.x; i < vc; i += BLOCK_SIZE) {
        float4 v = rp4[i];
        float d0=v.x-mu, d1=v.y-mu, d2=v.z-mu, d3=v.w-mu;
        sq += d0*d0 + d1*d1 + d2*d2 + d3*d3;
    }
    for (int i = threadIdx.x; i < rem; i += BLOCK_SIZE) {
        float d = rp[vc*4+i] - mu; sq += d*d;
    }
    float tsq = block_reduce_sum_t<BLOCK_SIZE>(sq, smem);
    if (threadIdx.x == 0) output[row] = sqrtf(tsq);
}

// FP16
__global__ void denominator_fp16_kernel(
    const __half* __restrict__ x, float* __restrict__ output,
    int rows, int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __half* rp = x + row * cols;
    __shared__ float smem[BLOCK_SIZE / WARP_SIZE];

    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += BLOCK_SIZE)
        s += __half2float(rp[i]);
    float total = block_reduce_sum_t<BLOCK_SIZE>(s, smem);

    __shared__ float mu;
    if (threadIdx.x == 0) mu = total / (float)cols;
    __syncthreads();

    float sq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += BLOCK_SIZE) {
        float d = __half2float(rp[i]) - mu; sq += d*d;
    }
    float tsq = block_reduce_sum_t<BLOCK_SIZE>(sq, smem);
    if (threadIdx.x == 0) output[row] = sqrtf(tsq);
}

// ============================================================================
// V1: Fused denominator + normalize (LayerNorm), 256 threads
// Computes mean & std of x, then: raw_output = raw_output / std + b_new
// ============================================================================

// FP32
__global__ void denominator_normalize_fp32_kernel(
    const float* __restrict__ x, float* __restrict__ raw_output,
    const float* __restrict__ b_new,
    int rows, int h, int out_dim, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * h;
    float* or_ = raw_output + row * out_dim;
    __shared__ float smem[BLOCK_SIZE / WARP_SIZE];

    float s = 0.0f;
    int vc = h/4, rem = h%4;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    for (int i = threadIdx.x; i < vc; i += BLOCK_SIZE) {
        float4 v = xr4[i]; s += v.x+v.y+v.z+v.w;
    }
    for (int i = threadIdx.x; i < rem; i += BLOCK_SIZE) s += xr[vc*4+i];
    float total = block_reduce_sum_t<BLOCK_SIZE>(s, smem);

    __shared__ float mu;
    if (threadIdx.x == 0) mu = total / (float)h;
    __syncthreads();

    float sq = 0.0f;
    for (int i = threadIdx.x; i < vc; i += BLOCK_SIZE) {
        float4 v = xr4[i];
        float d0=v.x-mu, d1=v.y-mu, d2=v.z-mu, d3=v.w-mu;
        sq += d0*d0+d1*d1+d2*d2+d3*d3;
    }
    for (int i = threadIdx.x; i < rem; i += BLOCK_SIZE) {
        float d = xr[vc*4+i]-mu; sq += d*d;
    }
    float tsq = block_reduce_sum_t<BLOCK_SIZE>(sq, smem);

    __shared__ float inv;
    if (threadIdx.x == 0) inv = 1.0f / sqrtf(tsq / (float)h + eps);
    __syncthreads();
    float iv = inv;

    int ov = out_dim/4, orem = out_dim%4;
    float4* or4 = reinterpret_cast<float4*>(or_);
    const float4* bn4 = reinterpret_cast<const float4*>(b_new);
    for (int i = threadIdx.x; i < ov; i += BLOCK_SIZE) {
        float4 o = or4[i], b = bn4[i];
        o.x = o.x*iv+b.x; o.y = o.y*iv+b.y; o.z = o.z*iv+b.z; o.w = o.w*iv+b.w;
        or4[i] = o;
    }
    for (int i = threadIdx.x; i < orem; i += BLOCK_SIZE) {
        int c = ov*4+i; or_[c] = or_[c]*iv + b_new[c];
    }
}

// FP16
__global__ void denominator_normalize_fp16_kernel(
    const __half* __restrict__ x, __half* __restrict__ raw_output,
    const __half* __restrict__ b_new,
    int rows, int h, int out_dim, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __half* xr = x + row * h;
    __half* or_ = raw_output + row * out_dim;
    __shared__ float smem[BLOCK_SIZE / WARP_SIZE];

    float s = 0.0f;
    for (int i = threadIdx.x; i < h; i += BLOCK_SIZE)
        s += __half2float(xr[i]);
    float total = block_reduce_sum_t<BLOCK_SIZE>(s, smem);

    __shared__ float mu;
    if (threadIdx.x == 0) mu = total / (float)h;
    __syncthreads();

    float sq = 0.0f;
    for (int i = threadIdx.x; i < h; i += BLOCK_SIZE) {
        float d = __half2float(xr[i]) - mu; sq += d*d;
    }
    float tsq = block_reduce_sum_t<BLOCK_SIZE>(sq, smem);

    __shared__ float inv;
    if (threadIdx.x == 0) inv = 1.0f / sqrtf(tsq / (float)h + eps);
    __syncthreads();
    float iv = inv;

    for (int i = threadIdx.x; i < out_dim; i += BLOCK_SIZE) {
        float val = __half2float(or_[i]) * iv + __half2float(b_new[i]);
        or_[i] = __float2half(val);
    }
}

// ============================================================================
// V3: Welford + fused normalize + 512 threads (LayerNorm)
// ============================================================================

__device__ __forceinline__ void warp_welford(float& count, float& mean, float& M2) {
    #pragma unroll
    for (int off = WARP_SIZE/2; off > 0; off >>= 1) {
        float oc = __shfl_down_sync(0xFFFFFFFF, count, off);
        float om = __shfl_down_sync(0xFFFFFFFF, mean, off);
        float oM = __shfl_down_sync(0xFFFFFFFF, M2, off);
        float n = count + oc;
        if (n > 0.0f) {
            float d = om - mean;
            float nm = mean + d * oc / n;
            M2 = M2 + oM + d*d*count*oc/n;
            mean = nm; count = n;
        }
    }
}

// FP32
__global__ void denominator_normalize_welford_512_fp32_kernel(
    const float* __restrict__ x, float* __restrict__ raw_output,
    const float* __restrict__ b_new,
    int rows, int h, int out_dim, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * h;
    float* or_ = raw_output + row * out_dim;

    float count=0, mean=0, M2=0;
    int vc = h/4, rem = h%4;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    for (int i = threadIdx.x; i < vc; i += BLOCK_SIZE_512) {
        float4 v = xr4[i];
        float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            count += 1.0f; float d = vals[j]-mean; mean += d/count;
            M2 += d*(vals[j]-mean);
        }
    }
    for (int i = threadIdx.x; i < rem; i += BLOCK_SIZE_512) {
        float val = xr[vc*4+i]; count += 1.0f;
        float d = val-mean; mean += d/count; M2 += d*(val-mean);
    }
    warp_welford(count, mean, M2);

    int lane = threadIdx.x%WARP_SIZE, wid = threadIdx.x/WARP_SIZE;
    constexpr int NW = BLOCK_SIZE_512/WARP_SIZE;
    __shared__ float sc[NW], sm[NW], sM[NW];
    if (lane==0) { sc[wid]=count; sm[wid]=mean; sM[wid]=M2; }
    __syncthreads();
    if (wid==0) {
        count = lane<NW ? sc[lane] : 0; mean = lane<NW ? sm[lane] : 0;
        M2 = lane<NW ? sM[lane] : 0; warp_welford(count, mean, M2);
    }
    __shared__ float inv;
    if (threadIdx.x==0) inv = 1.0f / sqrtf(M2/(float)h + eps);
    __syncthreads();
    float iv = inv;

    int ov = out_dim/4, orem = out_dim%4;
    float4* or4 = reinterpret_cast<float4*>(or_);
    const float4* bn4 = reinterpret_cast<const float4*>(b_new);
    for (int i = threadIdx.x; i < ov; i += BLOCK_SIZE_512) {
        float4 o = or4[i], b = bn4[i];
        o.x=o.x*iv+b.x; o.y=o.y*iv+b.y; o.z=o.z*iv+b.z; o.w=o.w*iv+b.w;
        or4[i] = o;
    }
    for (int i = threadIdx.x; i < orem; i += BLOCK_SIZE_512) {
        int c = ov*4+i; or_[c] = or_[c]*iv + b_new[c];
    }
}

// FP16
__global__ void denominator_normalize_welford_512_fp16_kernel(
    const __half* __restrict__ x, __half* __restrict__ raw_output,
    const __half* __restrict__ b_new,
    int rows, int h, int out_dim, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __half* xr = x + row * h;
    __half* or_ = raw_output + row * out_dim;

    float count=0, mean=0, M2=0;
    for (int i = threadIdx.x; i < h; i += BLOCK_SIZE_512) {
        float val = __half2float(xr[i]);
        count += 1.0f; float d = val-mean; mean += d/count;
        M2 += d*(val-mean);
    }
    warp_welford(count, mean, M2);

    int lane = threadIdx.x%WARP_SIZE, wid = threadIdx.x/WARP_SIZE;
    constexpr int NW = BLOCK_SIZE_512/WARP_SIZE;
    __shared__ float sc[NW], sm[NW], sM[NW];
    if (lane==0) { sc[wid]=count; sm[wid]=mean; sM[wid]=M2; }
    __syncthreads();
    if (wid==0) {
        count = lane<NW ? sc[lane] : 0; mean = lane<NW ? sm[lane] : 0;
        M2 = lane<NW ? sM[lane] : 0; warp_welford(count, mean, M2);
    }
    __shared__ float inv;
    if (threadIdx.x==0) inv = 1.0f / sqrtf(M2/(float)h + eps);
    __syncthreads();
    float iv = inv;

    for (int i = threadIdx.x; i < out_dim; i += BLOCK_SIZE_512) {
        float val = __half2float(or_[i]) * iv + __half2float(b_new[i]);
        or_[i] = __float2half(val);
    }
}

// ============================================================================
// RMSNorm kernels — rms(x) = sqrt(mean(x^2) + eps), no mean subtraction
// ============================================================================

// V1 FP32
__global__ void rmsnorm_normalize_fp32_kernel(
    const float* __restrict__ x, float* __restrict__ raw_output,
    const float* __restrict__ b_new,
    int rows, int h, int out_dim, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * h;
    float* or_ = raw_output + row * out_dim;
    __shared__ float smem[BLOCK_SIZE / WARP_SIZE];

    float sq = 0.0f;
    int vc = h/4, rem = h%4;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    for (int i = threadIdx.x; i < vc; i += BLOCK_SIZE) {
        float4 v = xr4[i]; sq += v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;
    }
    for (int i = threadIdx.x; i < rem; i += BLOCK_SIZE) {
        float v = xr[vc*4+i]; sq += v*v;
    }
    float tsq = block_reduce_sum_t<BLOCK_SIZE>(sq, smem);

    __shared__ float inv;
    if (threadIdx.x == 0) inv = 1.0f / sqrtf(tsq / (float)h + eps);
    __syncthreads();
    float iv = inv;

    int ov = out_dim/4, orem = out_dim%4;
    float4* or4 = reinterpret_cast<float4*>(or_);
    const float4* bn4 = reinterpret_cast<const float4*>(b_new);
    for (int i = threadIdx.x; i < ov; i += BLOCK_SIZE) {
        float4 o = or4[i], b = bn4[i];
        o.x=o.x*iv+b.x; o.y=o.y*iv+b.y; o.z=o.z*iv+b.z; o.w=o.w*iv+b.w;
        or4[i] = o;
    }
    for (int i = threadIdx.x; i < orem; i += BLOCK_SIZE) {
        int c = ov*4+i; or_[c] = or_[c]*iv + b_new[c];
    }
}

// V1 FP16
__global__ void rmsnorm_normalize_fp16_kernel(
    const __half* __restrict__ x, __half* __restrict__ raw_output,
    const __half* __restrict__ b_new,
    int rows, int h, int out_dim, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __half* xr = x + row * h;
    __half* or_ = raw_output + row * out_dim;
    __shared__ float smem[BLOCK_SIZE / WARP_SIZE];

    float sq = 0.0f;
    for (int i = threadIdx.x; i < h; i += BLOCK_SIZE) {
        float v = __half2float(xr[i]); sq += v*v;
    }
    float tsq = block_reduce_sum_t<BLOCK_SIZE>(sq, smem);

    __shared__ float inv;
    if (threadIdx.x == 0) inv = 1.0f / sqrtf(tsq / (float)h + eps);
    __syncthreads();
    float iv = inv;

    for (int i = threadIdx.x; i < out_dim; i += BLOCK_SIZE) {
        float val = __half2float(or_[i]) * iv + __half2float(b_new[i]);
        or_[i] = __float2half(val);
    }
}

// V3 RMSNorm FP32: 512 threads
__global__ void rmsnorm_normalize_512_fp32_kernel(
    const float* __restrict__ x, float* __restrict__ raw_output,
    const float* __restrict__ b_new,
    int rows, int h, int out_dim, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + row * h;
    float* or_ = raw_output + row * out_dim;
    __shared__ float smem[BLOCK_SIZE_512 / WARP_SIZE];

    float sq = 0.0f;
    int vc = h/4, rem = h%4;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    for (int i = threadIdx.x; i < vc; i += BLOCK_SIZE_512) {
        float4 v = xr4[i]; sq += v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w;
    }
    for (int i = threadIdx.x; i < rem; i += BLOCK_SIZE_512) {
        float v = xr[vc*4+i]; sq += v*v;
    }
    float tsq = block_reduce_sum_t<BLOCK_SIZE_512>(sq, smem);

    __shared__ float inv;
    if (threadIdx.x == 0) inv = 1.0f / sqrtf(tsq / (float)h + eps);
    __syncthreads();
    float iv = inv;

    int ov = out_dim/4, orem = out_dim%4;
    float4* or4 = reinterpret_cast<float4*>(or_);
    const float4* bn4 = reinterpret_cast<const float4*>(b_new);
    for (int i = threadIdx.x; i < ov; i += BLOCK_SIZE_512) {
        float4 o = or4[i], b = bn4[i];
        o.x=o.x*iv+b.x; o.y=o.y*iv+b.y; o.z=o.z*iv+b.z; o.w=o.w*iv+b.w;
        or4[i] = o;
    }
    for (int i = threadIdx.x; i < orem; i += BLOCK_SIZE_512) {
        int c = ov*4+i; or_[c] = or_[c]*iv + b_new[c];
    }
}

// V3 RMSNorm FP16: 512 threads
__global__ void rmsnorm_normalize_512_fp16_kernel(
    const __half* __restrict__ x, __half* __restrict__ raw_output,
    const __half* __restrict__ b_new,
    int rows, int h, int out_dim, float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const __half* xr = x + row * h;
    __half* or_ = raw_output + row * out_dim;
    __shared__ float smem[BLOCK_SIZE_512 / WARP_SIZE];

    float sq = 0.0f;
    for (int i = threadIdx.x; i < h; i += BLOCK_SIZE_512) {
        float v = __half2float(xr[i]); sq += v*v;
    }
    float tsq = block_reduce_sum_t<BLOCK_SIZE_512>(sq, smem);

    __shared__ float inv;
    if (threadIdx.x == 0) inv = 1.0f / sqrtf(tsq / (float)h + eps);
    __syncthreads();
    float iv = inv;

    for (int i = threadIdx.x; i < out_dim; i += BLOCK_SIZE_512) {
        float val = __half2float(or_[i]) * iv + __half2float(b_new[i]);
        or_[i] = __float2half(val);
    }
}

// ============================================================================
// Welford denominator-only (V2, fp32 only)
// ============================================================================
__global__ void denominator_welford_fp32_kernel(
    const float* __restrict__ x, float* __restrict__ output,
    int rows, int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* rp = x + row * cols;

    float count=0, mean=0, M2=0;
    int vc = cols/4, rem = cols%4;
    const float4* rp4 = reinterpret_cast<const float4*>(rp);
    for (int i = threadIdx.x; i < vc; i += BLOCK_SIZE) {
        float4 v = rp4[i];
        float vals[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j=0; j<4; j++) {
            count+=1; float d=vals[j]-mean; mean+=d/count; M2+=d*(vals[j]-mean);
        }
    }
    for (int i = threadIdx.x; i < rem; i += BLOCK_SIZE) {
        float val = rp[vc*4+i]; count+=1;
        float d=val-mean; mean+=d/count; M2+=d*(val-mean);
    }
    warp_welford(count, mean, M2);

    int lane = threadIdx.x%WARP_SIZE, wid = threadIdx.x/WARP_SIZE;
    constexpr int NW = BLOCK_SIZE/WARP_SIZE;
    __shared__ float sc[NW], sm[NW], sM[NW];
    if (lane==0) { sc[wid]=count; sm[wid]=mean; sM[wid]=M2; }
    __syncthreads();
    if (wid==0) {
        count = lane<NW ? sc[lane]:0; mean = lane<NW ? sm[lane]:0;
        M2 = lane<NW ? sM[lane]:0; warp_welford(count, mean, M2);
    }
    if (threadIdx.x == 0) output[row] = sqrtf(M2);
}

// ============================================================================
// Host dispatch
// ============================================================================

torch::Tensor compute_denominator_cuda(torch::Tensor x, c10::optional<int64_t> stream_ptr) {
    TORCH_CHECK(x.dim() == 2 && x.is_cuda(), "Need 2D CUDA tensor");
    int rows = x.size(0), cols = x.size(1);
    auto out = torch::empty({rows}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (x.scalar_type() == torch::kFloat32)
        denominator_fp32_kernel<<<rows, BLOCK_SIZE, 0, stream>>>(
            x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    else if (x.scalar_type() == torch::kFloat16)
        denominator_fp16_kernel<<<rows, BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            out.data_ptr<float>(), rows, cols);
    else
        TORCH_CHECK(false, "Only fp32/fp16 supported");
    return out;
}

void denominator_normalize_cuda(
    torch::Tensor x, torch::Tensor raw_output, torch::Tensor b_new, int h, float eps
) {
    TORCH_CHECK(x.dim()==2 && raw_output.dim()==2, "Need 2D");
    int rows = x.size(0), out_dim = raw_output.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (x.scalar_type() == torch::kFloat32)
        denominator_normalize_fp32_kernel<<<rows, BLOCK_SIZE, 0, stream>>>(
            x.data_ptr<float>(), raw_output.data_ptr<float>(),
            b_new.data_ptr<float>(), rows, h, out_dim, eps);
    else if (x.scalar_type() == torch::kFloat16)
        denominator_normalize_fp16_kernel<<<rows, BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(raw_output.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(b_new.data_ptr<at::Half>()),
            rows, h, out_dim, eps);
    else
        TORCH_CHECK(false, "Only fp32/fp16 (no bf16 on ROCm — use .half())");
}

torch::Tensor compute_denominator_welford_cuda(torch::Tensor x, c10::optional<int64_t> stream_ptr) {
    TORCH_CHECK(x.dim()==2 && x.is_cuda() && x.scalar_type()==torch::kFloat32, "Need 2D fp32 CUDA");
    int rows = x.size(0), cols = x.size(1);
    auto out = torch::empty({rows}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    denominator_welford_fp32_kernel<<<rows, BLOCK_SIZE, 0, stream>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
    return out;
}

void denominator_normalize_welford_512_cuda(
    torch::Tensor x, torch::Tensor raw_output, torch::Tensor b_new, int h, float eps
) {
    TORCH_CHECK(x.dim()==2 && raw_output.dim()==2, "Need 2D");
    int rows = x.size(0), out_dim = raw_output.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (x.scalar_type() == torch::kFloat32)
        denominator_normalize_welford_512_fp32_kernel<<<rows, BLOCK_SIZE_512, 0, stream>>>(
            x.data_ptr<float>(), raw_output.data_ptr<float>(),
            b_new.data_ptr<float>(), rows, h, out_dim, eps);
    else if (x.scalar_type() == torch::kFloat16)
        denominator_normalize_welford_512_fp16_kernel<<<rows, BLOCK_SIZE_512, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(raw_output.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(b_new.data_ptr<at::Half>()),
            rows, h, out_dim, eps);
    else
        TORCH_CHECK(false, "Only fp32/fp16");
}

void rmsnorm_normalize_cuda(
    torch::Tensor x, torch::Tensor raw_output, torch::Tensor b_new, int h, float eps
) {
    TORCH_CHECK(x.dim()==2 && raw_output.dim()==2, "Need 2D");
    int rows = x.size(0), out_dim = raw_output.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (x.scalar_type() == torch::kFloat32)
        rmsnorm_normalize_fp32_kernel<<<rows, BLOCK_SIZE, 0, stream>>>(
            x.data_ptr<float>(), raw_output.data_ptr<float>(),
            b_new.data_ptr<float>(), rows, h, out_dim, eps);
    else if (x.scalar_type() == torch::kFloat16)
        rmsnorm_normalize_fp16_kernel<<<rows, BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(raw_output.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(b_new.data_ptr<at::Half>()),
            rows, h, out_dim, eps);
    else
        TORCH_CHECK(false, "Only fp32/fp16");
}

void rmsnorm_normalize_512_cuda(
    torch::Tensor x, torch::Tensor raw_output, torch::Tensor b_new, int h, float eps
) {
    TORCH_CHECK(x.dim()==2 && raw_output.dim()==2, "Need 2D");
    int rows = x.size(0), out_dim = raw_output.size(1);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    if (x.scalar_type() == torch::kFloat32)
        rmsnorm_normalize_512_fp32_kernel<<<rows, BLOCK_SIZE_512, 0, stream>>>(
            x.data_ptr<float>(), raw_output.data_ptr<float>(),
            b_new.data_ptr<float>(), rows, h, out_dim, eps);
    else if (x.scalar_type() == torch::kFloat16)
        rmsnorm_normalize_512_fp16_kernel<<<rows, BLOCK_SIZE_512, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(raw_output.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(b_new.data_ptr<at::Half>()),
            rows, h, out_dim, eps);
    else
        TORCH_CHECK(false, "Only fp32/fp16");
}
