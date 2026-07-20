#!/usr/bin/env python3
"""
Smoke test: JIT-compile the HIP extension on MI300X and run a quick
correctness check for the denominator/normalize kernels.

Usage (on the MI300X box):
    cd /workspace/mi300x-fused-layernorm-linear
    python scripts/smoke_test_mi300x.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
print(f"PyTorch {torch.__version__}")
print(f"ROCm/HIP: {torch.version.hip}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Arch: {torch.cuda.get_device_properties(0).gcnArchName}")
print()

print("=== JIT-compiling extension (first run takes ~1min) ===")
from src.load_cuda import denominator_cuda
print("Extension loaded OK!\n")

DEVICE = "cuda"
H = 4096  # OPT-6.7B hidden dim

def test_denominator_basic():
    """Test V0: compute_denominator returns correct ||x - mean(x)||."""
    print("--- V0: compute_denominator ---")
    x = torch.randn(4, H, device=DEVICE, dtype=torch.float32)
    v = denominator_cuda.compute_denominator(x)
    # Reference: ||x_row - mean(x_row)||_2
    x_centered = x - x.mean(dim=1, keepdim=True)
    v_ref = x_centered.norm(dim=1)
    err = (v - v_ref).abs().max().item()
    print(f"  max|diff| = {err:.6e}  ({'PASS' if err < 1e-3 else 'FAIL'})")
    return err < 1e-3

def test_v1_fp16():
    """Test V1: denominator_normalize in FP16."""
    print("--- V1: denominator_normalize FP16 ---")
    x = torch.randn(4, H, device=DEVICE, dtype=torch.float16)
    W = torch.randn(512, H, device=DEVICE, dtype=torch.float16)
    b = torch.randn(512, device=DEVICE, dtype=torch.float16)

    # Fused path
    raw = torch.nn.functional.linear(x, W)
    raw_fused = raw.clone()
    denominator_cuda.denominator_normalize(x, raw_fused, b, H, 1e-5)

    # Reference: LayerNorm then linear
    x_f = x.float()
    mean = x_f.mean(dim=1, keepdim=True)
    var = ((x_f - mean) ** 2).mean(dim=1, keepdim=True)
    std = (var + 1e-5).sqrt()
    ref = raw / std.half() + b

    cos = torch.nn.functional.cosine_similarity(
        raw_fused.flatten().float(), ref.flatten().float(), dim=0).item()
    md = (raw_fused.float() - ref.float()).abs().max().item()
    print(f"  cosine={cos:.6f}  max|diff|={md:.4f}  ({'PASS' if cos > 0.99 else 'FAIL'})")
    return cos > 0.99

def test_v3_fp16():
    """Test V3: denominator_normalize_welford_512 in FP16."""
    print("--- V3: denominator_normalize_welford_512 FP16 ---")
    x = torch.randn(4, H, device=DEVICE, dtype=torch.float16)
    W = torch.randn(512, H, device=DEVICE, dtype=torch.float16)
    b = torch.randn(512, device=DEVICE, dtype=torch.float16)

    raw = torch.nn.functional.linear(x, W)
    raw_fused = raw.clone()
    denominator_cuda.denominator_normalize_welford_512(x, raw_fused, b, H, 1e-5)

    x_f = x.float()
    mean = x_f.mean(dim=1, keepdim=True)
    var = ((x_f - mean) ** 2).mean(dim=1, keepdim=True)
    std = (var + 1e-5).sqrt()
    ref = raw / std.half() + b

    cos = torch.nn.functional.cosine_similarity(
        raw_fused.flatten().float(), ref.flatten().float(), dim=0).item()
    md = (raw_fused.float() - ref.float()).abs().max().item()
    print(f"  cosine={cos:.6f}  max|diff|={md:.4f}  ({'PASS' if cos > 0.99 else 'FAIL'})")
    return cos > 0.99

def test_rmsnorm_v1_fp16():
    """Test RMSNorm V1 FP16."""
    print("--- RMSNorm V1: rmsnorm_normalize FP16 ---")
    x = torch.randn(4, H, device=DEVICE, dtype=torch.float16)
    W = torch.randn(512, H, device=DEVICE, dtype=torch.float16)
    b = torch.randn(512, device=DEVICE, dtype=torch.float16)

    raw = torch.nn.functional.linear(x, W)
    raw_fused = raw.clone()
    denominator_cuda.rmsnorm_normalize(x, raw_fused, b, H, 1e-6)

    x_f = x.float()
    rms = (x_f.pow(2).mean(dim=1, keepdim=True) + 1e-6).sqrt()
    ref = raw / rms.half() + b

    cos = torch.nn.functional.cosine_similarity(
        raw_fused.flatten().float(), ref.flatten().float(), dim=0).item()
    md = (raw_fused.float() - ref.float()).abs().max().item()
    print(f"  cosine={cos:.6f}  max|diff|={md:.4f}  ({'PASS' if cos > 0.99 else 'FAIL'})")
    return cos > 0.99

def test_rmsnorm_v3_fp16():
    """Test RMSNorm V3 FP16."""
    print("--- RMSNorm V3: rmsnorm_normalize_512 FP16 ---")
    x = torch.randn(4, H, device=DEVICE, dtype=torch.float16)
    W = torch.randn(512, H, device=DEVICE, dtype=torch.float16)
    b = torch.randn(512, device=DEVICE, dtype=torch.float16)

    raw = torch.nn.functional.linear(x, W)
    raw_fused = raw.clone()
    denominator_cuda.rmsnorm_normalize_512(x, raw_fused, b, H, 1e-6)

    x_f = x.float()
    rms = (x_f.pow(2).mean(dim=1, keepdim=True) + 1e-6).sqrt()
    ref = raw / rms.half() + b

    cos = torch.nn.functional.cosine_similarity(
        raw_fused.flatten().float(), ref.flatten().float(), dim=0).item()
    md = (raw_fused.float() - ref.float()).abs().max().item()
    print(f"  cosine={cos:.6f}  max|diff|={md:.4f}  ({'PASS' if cos > 0.99 else 'FAIL'})")
    return cos > 0.99

results = [
    test_denominator_basic(),
    test_v1_fp16(),
    test_v3_fp16(),
    test_rmsnorm_v1_fp16(),
    test_rmsnorm_v3_fp16(),
]

print(f"\n{'='*40}")
print(f"Results: {sum(results)}/{len(results)} passed")
if all(results):
    print("All smoke tests passed on MI300X!")
else:
    print("SOME TESTS FAILED — check output above")
    sys.exit(1)
