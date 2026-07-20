#!/usr/bin/env python3
"""
OPT-6.7B LayerNorm+Linear fusion benchmark on MI300X.

Compares fused vs non-fused for the attention input path
(self_attn_layer_norm -> q/k/v_proj) across batch/seq shapes.

Usage:
    python benchmark_opt_mi300x.py --model facebook/opt-6.7b --variant V1
    python benchmark_opt_mi300x.py --model facebook/opt-6.7b --variant V3
"""
import argparse
import gc
import sys
import os
import csv
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.weight_transform import compute_fused_weights, transform_opt_layer
from src.fused_forward import FusedLNLinearV1, FusedLNLinearV3

DEVICE = "cuda"
DTYPE = torch.float16
WARMUP_ITERS = 50
MEASURE_ITERS = 200
SHAPE_SWEEP = [
    (1, 128), (1, 512), (1, 2048),
    (8, 128), (8, 512), (8, 2048),
    (32, 128), (32, 512), (32, 2048),
]


class BaselineProjs(nn.Module):
    def __init__(self, ln, projs):
        super().__init__()
        self.ln = ln
        self.projs = nn.ModuleList(projs)

    def forward(self, x):
        n = self.ln(x)
        return tuple(p(n) for p in self.projs)


class FusedProjs(nn.Module):
    def __init__(self, mods):
        super().__init__()
        self.mods = nn.ModuleList(mods)

    def forward(self, x):
        return tuple(m(x) for m in self.mods)


def measure_latency(module, x, warmup=WARMUP_ITERS, iters=MEASURE_ITERS):
    for _ in range(warmup):
        module(x)
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        start_events[i].record()
        module(x)
        end_events[i].record()

    torch.cuda.synchronize()
    times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    times.sort()
    return times


def measure_peak_memory(module, x):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    module(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e6


def measure_equivalence(fused_mod, baseline_mod, x):
    with torch.no_grad():
        out_f = fused_mod(x)
        out_b = baseline_mod(x)
    if isinstance(out_f, tuple):
        out_f = torch.cat([o.flatten() for o in out_f])
        out_b = torch.cat([o.flatten() for o in out_b])
    else:
        out_f = out_f.flatten()
        out_b = out_b.flatten()
    md = (out_f.float() - out_b.float()).abs().max().item()
    cos = F.cosine_similarity(out_f.float(), out_b.float(), dim=0).item()
    return md, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/opt-6.7b")
    ap.add_argument("--cache-dir", default=None, help="HF cache dir (default: HF_HOME env)")
    ap.add_argument("--variant", default="V1", choices=["V1", "V3"])
    ap.add_argument("--path", default="attn", choices=["attn", "ffn"])
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_path = args.out or f"benchmark_opt_{args.path}_{args.variant}_mi300x.csv"

    cls = {"V1": FusedLNLinearV1, "V3": FusedLNLinearV3}[args.variant]

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    if hasattr(torch.version, "hip") and torch.version.hip:
        print(f"ROCm/HIP: {torch.version.hip}")
    print(f"PyTorch {torch.__version__}")
    print(f"Model: {args.model}  variant: {args.variant}  layer: {args.layer}")
    print(f"Warmup: {WARMUP_ITERS}  Measure: {MEASURE_ITERS}")

    from transformers import OPTForCausalLM
    print("Loading model (CPU) ...")
    model = OPTForCausalLM.from_pretrained(
        args.model, torch_dtype=DTYPE, cache_dir=args.cache_dir)
    layer = model.model.decoder.layers[args.layer]

    if args.path == "attn":
        ln = layer.self_attn_layer_norm
        projs = [layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj]
        fused_keys = ["attn_q_proj", "attn_k_proj", "attn_v_proj"]
    else:
        ln = layer.final_layer_norm
        projs = [layer.fc1]
        fused_keys = ["fc1"]

    hidden_dim = projs[0].weight.shape[1]
    out_dim = sum(p.weight.shape[0] for p in projs)
    baseline = BaselineProjs(ln, projs).to(DEVICE, dtype=DTYPE).eval()

    fw = transform_opt_layer(layer)
    mods = []
    for key in fused_keys:
        W_new, b_new, h, eps = fw[key]
        W_new, b_new = W_new.to(DEVICE, DTYPE), b_new.to(DEVICE, DTYPE)
        mods.append(cls(W_new, b_new, h, eps))
    fused = FusedProjs(mods).to(DEVICE).eval()

    del model
    gc.collect()
    torch.cuda.empty_cache()

    rows = []
    for (batch, seq_len) in SHAPE_SWEEP:
        print(f"\n{'='*60}")
        print(f"Shape: batch={batch} seq={seq_len} hidden={hidden_dim} out={out_dim}")
        print(f"{'='*60}")

        x = torch.randn(batch, seq_len, hidden_dim, device=DEVICE, dtype=DTYPE)

        print("  latency (non-fused)...")
        nf_times = measure_latency(baseline, x)
        print("  latency (fused)...")
        f_times = measure_latency(fused, x)

        nf_med = sorted(nf_times)[len(nf_times)//2]
        f_med = sorted(f_times)[len(f_times)//2]
        speedup = nf_med / f_med if f_med > 0 else 0

        print("  peak memory...")
        nf_mem = measure_peak_memory(baseline, x)
        f_mem = measure_peak_memory(fused, x)

        print("  equivalence...")
        md, cos = measure_equivalence(fused, baseline, x)

        print(f"  median ms: fused={f_med:.3f} nf={nf_med:.3f} "
              f"speedup={speedup:.2f}x | cos={cos:.6f} max|diff|={md:.4f}")

        rows.append({
            "batch": batch, "seq_len": seq_len,
            "hidden": hidden_dim, "out_dim": out_dim,
            "nonfused_median_ms": round(nf_med, 4),
            "fused_median_ms": round(f_med, 4),
            "speedup": round(speedup, 3),
            "nonfused_peak_mem_mb": round(nf_mem, 2),
            "fused_peak_mem_mb": round(f_mem, 2),
            "max_abs_diff": round(md, 6),
            "cosine_sim": round(cos, 6),
        })

        del x
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print(f"\n{'='*60}")
    print(f"{'batch':>5} {'seq':>5} {'nf_ms':>8} {'f_ms':>8} {'speedup':>8} {'cos':>8}")
    print(f"{'-'*5:>5} {'-'*5:>5} {'-'*8:>8} {'-'*8:>8} {'-'*8:>8} {'-'*8:>8}")
    for r in rows:
        print(f"{r['batch']:>5} {r['seq_len']:>5} {r['nonfused_median_ms']:>8.3f} "
              f"{r['fused_median_ms']:>8.3f} {r['speedup']:>7.2f}x {r['cosine_sim']:>8.6f}")

    # Save CSV
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
