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

lib.rmsnorm_fp32.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_float,
    ctypes.c_void_p,
]
lib.rmsnorm_fp32.restype = ctypes.c_int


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


def rmsnorm_cuda(x, weight, eps=1e-5):
    if not x.is_cuda or not weight.is_cuda or x.device != weight.device:
        raise ValueError("Inputs must be on the same CUDA device")

    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError("Inputs must be FP32")

    if x.ndim != 2 or weight.shape != (x.shape[1],):
        raise ValueError("Weight must match the last dimension of the 2D input")

    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("Inputs must be contiguous")

    rows, hidden = x.shape
    if not (0 < rows <= 2**31 - 1 and 0 < hidden <= 2**31 - 1):
        raise ValueError("Invalid input dimensions")

    y = torch.empty_like(x)
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device).cuda_stream
        status = lib.rmsnorm_fp32(
            x.data_ptr(), weight.data_ptr(), y.data_ptr(), rows, hidden, eps, stream
        )

    if status != 0:
        raise RuntimeError(f"CUDA error code: {status}")

    return y

def residual_rmsnorm_split_cuda(x, residual, weight, eps=1e-5):
    # 校验交给下层两个函数，这里直接串联
    z = residual_add_cuda(x, residual)
    out = rmsnorm_cuda(z, weight, eps)
    return out