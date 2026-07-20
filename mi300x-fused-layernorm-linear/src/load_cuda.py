"""Load the denominator CUDA/HIP extension, building via JIT if needed."""
import os
import torch
import torch.utils.cpp_extension as ext

_orig_check = ext._check_cuda_version
ext._check_cuda_version = lambda *a, **k: None

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_IS_ROCM = hasattr(torch.version, "hip") and torch.version.hip is not None

if _IS_ROCM:
    # MI300X = gfx942, MI250X = gfx90a, MI210 = gfx90a
    _gcn = torch.cuda.get_device_properties(0).gcnArchName
    # gcnArchName returns e.g. "gfx942:sramecc+:xnack-"
    _ARCH = _gcn.split(":")[0]
    extra_cuda_cflags = [f"--offload-arch={_ARCH}", "-O3", "-ffast-math"]
    extra_cflags = ["-O3", "-D__HIP_PLATFORM_AMD__"]
else:
    _major, _minor = torch.cuda.get_device_capability()
    _ARCH = f"sm_{_major}{_minor}"
    extra_cuda_cflags = [f"-arch={_ARCH}", "-O3", "--use_fast_math"]
    extra_cflags = ["-O3"]

denominator_cuda = ext.load(
    name=f"denominator_cuda_{_ARCH}",
    sources=[
        os.path.join(_ROOT, "csrc", "denominator.cpp"),
        os.path.join(_ROOT, "csrc", "denominator_kernel.cu"),
    ],
    extra_cuda_cflags=extra_cuda_cflags,
    extra_cflags=extra_cflags,
    verbose=True,
)

ext._check_cuda_version = _orig_check
