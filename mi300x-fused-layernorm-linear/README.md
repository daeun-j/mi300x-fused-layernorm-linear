# MI300X LayerNorm+Linear Fusion (OPT-6.7B, FP16)

HIPified port of the H100 fused LayerNorm+Linear kernels for AMD MI300X (gfx942).

## Quick Start (on MI300X box)

```bash
# 1. Copy this directory to the MI300X instance
scp -r mi300x-fused-layernorm-linear/ root@<MI300X_IP>:/workspace/

# 2. SSH in
ssh root@<MI300X_IP>

# 3. Install transformers (if not already)
pip install transformers accelerate

# 4. Smoke test — JIT-compiles the HIP extension + correctness checks
cd /workspace/mi300x-fused-layernorm-linear
python scripts/smoke_test_mi300x.py

# 5. Create fused OPT-6.7B checkpoint (weight absorption, pure PyTorch)
python ../fuse_opt.py --model facebook/opt-6.7b --out-dir /workspace/models/fused --non-fused-dir /workspace/models/non-fused

# 6. Run the benchmark
python benchmark_opt_mi300x.py --model facebook/opt-6.7b --variant V1
python benchmark_opt_mi300x.py --model facebook/opt-6.7b --variant V3
```

## What changed from the H100 version

| File | Change |
|---|---|
| `src/load_cuda.py` | Auto-detect ROCm via `torch.version.hip`, use `--offload-arch=gfx942` instead of `-arch=sm_XX` |
| `csrc/denominator_kernel.cu` | HIP compatibility header: `__shfl_down` (no `_sync` mask needed on HIP), bf16 intrinsic fallbacks (`__halves2bfloat162`, `__bfloat162float`, etc.) |
| `src/fused_forward.py` | Skip NVTX on ROCm (not available) |
| `benchmark_opt_mi300x.py` | Self-contained benchmark (no dependency on Itamar's script) |

## Architecture

```
OPT-6.7B decoder layer (h=4096, FP16):

  [self_attn_layer_norm] -> [q_proj, k_proj, v_proj]   <-- FUSED (LN baked into weights)
  [final_layer_norm]     -> [fc1]                       <-- FUSED

  Fusion math (LayerNorm variant):
    W_new = ((W * gamma).T - column_mean).T   # center columns
    b_new = beta @ W.T + b
    Runtime: x @ W_new.T / std(x) + b_new    # std via custom HIP kernel
```

## MI300X specs relevant to this benchmark

- HBM3: 192 GB, ~5.3 TB/s bandwidth (vs H100 3.35 TB/s)
- 304 CUs (vs H100 132 SMs)
- CDNA3 architecture, warp size 64 (wavefront64)

**Note on warp size**: The kernels use `WARP_SIZE = 32`. On MI300X, HIP maps this to wavefront64 mode with the 32-wide warp shuffle compatibility layer. This works but may leave performance on the table. A wavefront64-native version could be explored as a follow-up.
