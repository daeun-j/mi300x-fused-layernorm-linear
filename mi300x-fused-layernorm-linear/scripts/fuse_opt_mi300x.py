#!/usr/bin/env python3
"""
Create a LayerNorm+Linear "fused" OPT checkpoint (weight absorption).

Per OPT decoder layer, absorbs the LayerNorm affine (gamma/beta) into the
downstream linear weights:
  self_attn_layer_norm -> q_proj, k_proj, v_proj
  final_layer_norm     -> fc1

Usage:
    python scripts/fuse_opt_mi300x.py \
        --model facebook/opt-6.7b \
        --cache-dir /workspace/models/opt-6.7b-cache \
        --out-dir /workspace/models/opt-6.7b-fused \
        --non-fused-dir /workspace/models/opt-6.7b-nonfused
"""
import argparse
import os
import torch
import torch.nn as nn


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/opt-6.7b")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--non-fused-dir", default=None)
    ap.add_argument("--skip-check", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer, OPTForCausalLM

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {args.model} on {dev} ...")

    cache_dir = args.cache_dir  # None이면 HF_HOME 환경변수 따라감
    tok = AutoTokenizer.from_pretrained(args.model, cache_dir=cache_dir)
    model = OPTForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, cache_dir=cache_dir
    ).to(dev).eval()

    if args.non_fused_dir:
        os.makedirs(args.non_fused_dir, exist_ok=True)
        print(f"Saving non-fused control to {args.non_fused_dir} ...")
        model.save_pretrained(args.non_fused_dir, safe_serialization=True)
        tok.save_pretrained(args.non_fused_dir)

    prompt = tok("The capital of France is", return_tensors="pt").to(dev)
    logits_before = None if args.skip_check else model(**prompt).logits.float().cpu()

    layers = model.model.decoder.layers
    print(f"Fusing {len(layers)} OPT decoder layers ...")

    def absorb(ln, linear):
        gamma = ln.weight.data.float()
        beta = ln.bias.data.float()
        W = linear.weight.data.float()
        b = linear.bias.data.float() if linear.bias is not None else torch.zeros(
            W.size(0), device=W.device, dtype=torch.float32)
        W_new = W * gamma.unsqueeze(0)
        b_new = beta @ W.t() + b
        linear.weight.data = W_new.to(linear.weight.dtype)
        if linear.bias is not None:
            linear.bias.data = b_new.to(linear.bias.dtype)
        else:
            linear.bias = nn.Parameter(b_new.to(linear.weight.dtype))

    for i, layer in enumerate(layers):
        ln1 = layer.self_attn_layer_norm
        for name in ("q_proj", "k_proj", "v_proj"):
            absorb(ln1, getattr(layer.self_attn, name))
        absorb(layer.final_layer_norm, layer.fc1)
        for ln in (ln1, layer.final_layer_norm):
            ln.weight.data.fill_(1.0)
            ln.bias.data.zero_()
        if (i + 1) % 8 == 0:
            print(f"  {i+1}/{len(layers)} layers")

    if not args.skip_check:
        logits_after = model(**prompt).logits.float().cpu()
        md = (logits_before - logits_after).abs().max().item()
        cos = torch.nn.functional.cosine_similarity(
            logits_before.flatten(), logits_after.flatten(), dim=0).item()
        print(f"Parity check: max|diff|={md:.4f}  cosine={cos:.8f}")
        if cos < 0.999:
            raise RuntimeError("Parity failed — not saving.")

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Saving fused checkpoint to {args.out_dir} ...")
    model.save_pretrained(args.out_dir, safe_serialization=True)
    tok.save_pretrained(args.out_dir)
    print("Done.")


if __name__ == "__main__":
    main()
