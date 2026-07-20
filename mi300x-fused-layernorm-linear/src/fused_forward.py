"""
Fused LayerNorm+Linear and RMSNorm+Linear forward pass.

Portable across CUDA (NVIDIA) and HIP (AMD ROCm). The matmul runs via
F.linear (cuBLAS / rocBLAS) and the denominator/normalize kernel runs as
a custom extension compiled by load_cuda.py.
"""

import os
import torch
import torch.nn.functional as F
from src.load_cuda import denominator_cuda

_USE_NVTX = os.environ.get("FUSED_LN_NVTX", "0") == "1"
_IS_ROCM = hasattr(torch.version, "hip") and torch.version.hip is not None


def _nvtx_range(name):
    if _USE_NVTX and not _IS_ROCM:
        return torch.cuda.nvtx.range(name)
    return _NullContext()


class _NullContext:
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass


class FusedLNLinear(torch.nn.Module):
    """V0: Fused LN+Linear with separate denominator stream."""

    def __init__(self, W_new, b_new, denom_stream, h, eps):
        super().__init__()
        self.register_buffer("W_new", W_new)
        self.register_buffer("b_new", b_new)
        self.denom_stream = denom_stream
        self.h = h
        self.eps = eps
        self._input_ready = torch.cuda.Event(enable_timing=False)
        self._denom_done = torch.cuda.Event(enable_timing=False)

    def forward(self, x):
        with _nvtx_range("FusedLNLinear_V0"):
            orig_shape = x.shape
            x_2d = x.reshape(-1, x.size(-1))

            default_stream = torch.cuda.current_stream()
            self._input_ready.record(default_stream)
            self.denom_stream.wait_event(self._input_ready)

            with torch.cuda.stream(self.denom_stream):
                v = denominator_cuda.compute_denominator(x_2d)

            raw_output = F.linear(x_2d, self.W_new)

            self._denom_done.record(self.denom_stream)
            default_stream.wait_event(self._denom_done)

            std = torch.sqrt(v * v / self.h + self.eps)
            output = raw_output / std.unsqueeze(-1) + self.b_new

            return output.reshape(orig_shape[:-1] + (output.size(-1),))


class FusedLNLinearV1(torch.nn.Module):
    """V1: Fused LN+Linear with fused denominator+normalize kernel."""

    def __init__(self, W_new, b_new, h, eps):
        super().__init__()
        self.register_buffer("W_new", W_new)
        self.register_buffer("b_new", b_new)
        self.h = h
        self.eps = eps

    def forward(self, x):
        with _nvtx_range("FusedLNLinear_V1"):
            orig_shape = x.shape
            x_2d = x.reshape(-1, x.size(-1))
            raw_output = F.linear(x_2d, self.W_new)
            denominator_cuda.denominator_normalize(x_2d, raw_output, self.b_new, self.h, self.eps)
            return raw_output.reshape(orig_shape[:-1] + (raw_output.size(-1),))


class FusedLNLinearV3(torch.nn.Module):
    """V3: Fused LN+Linear with Welford + fused normalize + 512 threads."""

    def __init__(self, W_new, b_new, h, eps):
        super().__init__()
        self.register_buffer("W_new", W_new)
        self.register_buffer("b_new", b_new)
        self.h = h
        self.eps = eps

    def forward(self, x):
        with _nvtx_range("FusedLNLinear_V3"):
            orig_shape = x.shape
            x_2d = x.reshape(-1, x.size(-1))
            raw_output = F.linear(x_2d, self.W_new)
            denominator_cuda.denominator_normalize_welford_512(x_2d, raw_output, self.b_new, self.h, self.eps)
            return raw_output.reshape(orig_shape[:-1] + (raw_output.size(-1),))


class FusedRMSNormLinearV1(torch.nn.Module):
    """V1: Fused RMSNorm+Linear (256 threads)."""

    def __init__(self, W_new, b_new, h, eps):
        super().__init__()
        self.register_buffer("W_new", W_new)
        self.register_buffer("b_new", b_new)
        self.h = h
        self.eps = eps

    def forward(self, x):
        with _nvtx_range("FusedRMSNormLinear_V1"):
            orig_shape = x.shape
            x_2d = x.reshape(-1, x.size(-1))
            raw_output = F.linear(x_2d, self.W_new)
            denominator_cuda.rmsnorm_normalize(x_2d, raw_output, self.b_new, self.h, self.eps)
            return raw_output.reshape(orig_shape[:-1] + (raw_output.size(-1),))


class FusedRMSNormLinearV3(torch.nn.Module):
    """V3: Fused RMSNorm+Linear (512 threads)."""

    def __init__(self, W_new, b_new, h, eps):
        super().__init__()
        self.register_buffer("W_new", W_new)
        self.register_buffer("b_new", b_new)
        self.h = h
        self.eps = eps

    def forward(self, x):
        with _nvtx_range("FusedRMSNormLinear_V3"):
            orig_shape = x.shape
            x_2d = x.reshape(-1, x.size(-1))
            raw_output = F.linear(x_2d, self.W_new)
            denominator_cuda.rmsnorm_normalize_512(x_2d, raw_output, self.b_new, self.h, self.eps)
            return raw_output.reshape(orig_shape[:-1] + (raw_output.size(-1),))


# Functional variants

def fused_rmsnorm_linear_forward_v1(x, W_new, b_new, h, eps=1e-6):
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.size(-1))
    raw_output = F.linear(x_2d, W_new)
    denominator_cuda.rmsnorm_normalize(x_2d, raw_output, b_new, h, eps)
    return raw_output.reshape(orig_shape[:-1] + (raw_output.size(-1),))


def fused_rmsnorm_linear_forward_v3(x, W_new, b_new, h, eps=1e-6):
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.size(-1))
    raw_output = F.linear(x_2d, W_new)
    denominator_cuda.rmsnorm_normalize_512(x_2d, raw_output, b_new, h, eps)
    return raw_output.reshape(orig_shape[:-1] + (raw_output.size(-1),))


def fused_ln_linear_forward_v1(x, W_new, b_new, h, eps=1e-5):
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.size(-1))
    raw_output = F.linear(x_2d, W_new)
    denominator_cuda.denominator_normalize(x_2d, raw_output, b_new, h, eps)
    return raw_output.reshape(orig_shape[:-1] + (raw_output.size(-1),))


def fused_ln_linear_forward_v3(x, W_new, b_new, h, eps=1e-5):
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.size(-1))
    raw_output = F.linear(x_2d, W_new)
    denominator_cuda.denominator_normalize_welford_512(x_2d, raw_output, b_new, h, eps)
    return raw_output.reshape(orig_shape[:-1] + (raw_output.size(-1),))


def fused_ln_linear_forward(x, W_new, b_new, denom_stream, h, eps=1e-5,
                             _input_ready=None, _denom_done=None):
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.size(-1))

    default_stream = torch.cuda.current_stream()
    if _input_ready is None:
        _input_ready = torch.cuda.Event(enable_timing=False)
    if _denom_done is None:
        _denom_done = torch.cuda.Event(enable_timing=False)

    _input_ready.record(default_stream)
    denom_stream.wait_event(_input_ready)

    with torch.cuda.stream(denom_stream):
        v = denominator_cuda.compute_denominator(x_2d)

    raw_output = F.linear(x_2d, W_new)

    _denom_done.record(denom_stream)
    default_stream.wait_event(_denom_done)

    std = torch.sqrt(v * v / h + eps)
    output = raw_output / std.unsqueeze(-1) + b_new

    return output.reshape(orig_shape[:-1] + (output.size(-1),))
