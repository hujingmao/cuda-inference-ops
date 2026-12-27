import ctypes
from pathlib import Path

import torch

lib_path = Path(__file__).resolve().parent / "build/libcuda_inference_ops.so"
lib = ctypes.CDLL(str(lib_path))

lib.residual_add_fp32.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_void_p,
]

lib.residual_add_fp32.restype = ctypes.c_int


def residual_add_cuda(x, residual):
    if not x.is_cuda or not residual.is_cuda:
        raise ValueError("Inputs must be CUDA tensors")

    if x.dtype != torch.float32 or residual.dtype != torch.float32:
        raise ValueError("Inputs must be FP32")

    if x.ndim != 2 or x.shape != residual.shape:
        raise ValueError("Inputs must have matching 2D shapes")

    if x.device != residual.device:
        raise ValueError("Inputs must be on the same device")

    if not x.is_contiguous() or not residual.is_contiguous():
        raise ValueError("Inputs must be contiguous")

    n = x.numel()

    if not 0 < n <= 2**31 - 1:
        raise ValueError("Invalid number of elements")

    z = torch.empty_like(x)

    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device).cuda_stream

        status = lib.residual_add_fp32(
            x.data_ptr(),
            residual.data_ptr(),
            z.data_ptr(),
            n,
            stream,
        )

    if status != 0:
        raise RuntimeError(f"CUDA error code: {status}")

    return z