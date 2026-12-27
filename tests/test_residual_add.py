import torch
import pytest
from cuda_ops import residual_add_cuda
from reference import residual_add_reference

def test_residual_add_small():
    # 构造 2×2 FP32 GPU tensor
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device="cuda")
    residual = torch.tensor([[0.1, 0.2], [0.3, 0.4]], dtype=torch.float32, device="cuda")

    # 调用自己写的 CUDA 算子
    z_cuda = residual_add_cuda(x, residual)
    torch.cuda.synchronize()

    # 参考实现（假设 residual_add_referenced 就是 x + residual）
    z_ref = residual_add_reference(x, residual)

    # 浮点比对，允许微小误差
    torch.testing.assert_close(z_cuda, z_ref, rtol=1e-5, atol=1e-5)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 255),
        (1, 256),
        (1, 257),
        (3, 257),
    ],
)
def test_residual_add_boundary(shape):
    rows, hidden = shape
    n = rows * hidden

    # 构造测试张量
    x = torch.arange(n, dtype=torch.float32, device="cuda").reshape(rows, hidden)
    residual = torch.full_like(x, 0.5)

    z_cuda = residual_add_cuda(x, residual)
    torch.cuda.synchronize()

    z_ref = residual_add_reference(x, residual)
    torch.testing.assert_close(z_cuda, z_ref, rtol=1e-5, atol=1e-5)