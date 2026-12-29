import torch
from cuda_ops import residual_rmsnorm_split_cuda
from reference import residual_rmsnorm_reference


def test_split_rmsnorm_small():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")
    residual = torch.tensor([[3.0, 0.0], [1.0, 2.0]], device="cuda")
    weight = torch.tensor([1.0, 2.0], device="cuda")

    actual = residual_rmsnorm_split_cuda(x, residual, weight)
    expected = residual_rmsnorm_reference(x, residual, weight)

    torch.cuda.synchronize()

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

import pytest


@pytest.mark.parametrize("rows, hidden", [
    (1, 1),
    (1, 127),
    (1, 128),
    (1, 129),
    (3, 257),
    (4, 1024),
])
def test_split_rmsnorm_shapes(rows, hidden):
    torch.manual_seed(42)

    x = torch.randn(rows, hidden, device="cuda", dtype=torch.float32)
    residual = torch.randn_like(x)
    weight = torch.randn(hidden, device="cuda", dtype=torch.float32)

    actual = residual_rmsnorm_split_cuda(x, residual, weight)
    expected = residual_rmsnorm_reference(x, residual, weight)

    torch.cuda.synchronize()

    torch.testing.assert_close(
        actual, expected, rtol=1e-5, atol=1e-6
    )

def test_rmsnorm_all_zero_input():
    # 形状、设备、dtype
    shape = (3, 257)
    device = "cuda"
    dtype = torch.float32

    # x、residual 全部为 0
    x = torch.zeros(shape, dtype=dtype, device=device)
    residual = torch.zeros(shape, dtype=dtype, device=device)

    # 非均匀权重，不要全零
    weight = torch.linspace(0.1, 2.0, shape[1], dtype=dtype, device=device)
    eps = 1e-6

    # 你的 CUDA 算子：residual add + rmsnorm
    out_cuda = residual_rmsnorm_split_cuda(x, residual, weight, eps)

    # PyTorch 参考流程
    z_ref = x + residual
    # 参考 RMSNorm
    rms = torch.rsqrt(z_ref.square().mean(dim=-1, keepdim=True) + eps)
    out_ref = z_ref * rms * weight

    # 校验：输出全部接近 0，并且和参考一致
    assert torch.allclose(out_cuda, out_ref, atol=1e-5)
    assert torch.allclose(out_cuda, torch.zeros_like(out_cuda), atol=1e-5)