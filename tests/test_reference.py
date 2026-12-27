import math
import torch
from reference import residual_rmsnorm_reference
import pytest
def test_rmsnorm_small():
    x=torch.tensor([[1,2],[3,4]],dtype=torch.float32,device="cuda")
    residual = torch.tensor([[3, 0], [1, 2]],dtype=torch.float32, device="cuda")
    weight = torch.tensor([1, 2],dtype=torch.float32, device="cuda")
    eps=1e-5
    y=residual_rmsnorm_reference(x,residual,weight,eps)
    expected = torch.tensor([
        [4 / math.sqrt(10 + eps), 4 / math.sqrt(10 + eps)],
        [4 / math.sqrt(26 + eps), 12 / math.sqrt(26 + eps)]
    ], dtype=torch.float32, device="cuda")
    torch.testing.assert_close(y,expected,rtol=1e-5,atol=1e-6)
def test_rmsnorm_zero():
    x = torch.zeros((2, 8), dtype=torch.float32, device="cuda")
    residual = torch.zeros((2, 8), dtype=torch.float32, device="cuda")
    weight = torch.ones(8, dtype=torch.float32, device="cuda")
    eps=1e-5
    y=residual_rmsnorm_reference(x,residual,weight,eps)
    expected = torch.zeros((2, 8), dtype=torch.float32, device="cuda")
    torch.testing.assert_close(y,expected,rtol=1e-5,atol=1e-6)
@pytest.mark.parametrize("rows, hidden", [
    (1, 8),
    (4, 16),
    (3, 257)
])
def test_rmsnorm_shapes(rows, hidden):
    x_data = [[(i + 1) + (j % 7) * 0.25
        for j in range(hidden)] for i in range(rows)]

    r_data = [[0.5 for j in range(hidden)]
        for i in range(rows)]

    w_data = [1 + (j % 5) * 0.25 for j in range(hidden)]

    expected_data = []
    eps = 1e-5

    for i in range(rows):
        z = [x_data[i][j] + r_data[i][j] for j in range(hidden)]
        rms = math.sqrt(sum(v * v for v in z) / hidden + eps)
        expected_data.append([z[j] / rms * w_data[j] for j in range(hidden)])
    x=torch.tensor(x_data,dtype=torch.float32,device="cuda")
    residual = torch.tensor(r_data, dtype=torch.float32, device="cuda")
    weight = torch.tensor(w_data, dtype=torch.float32, device="cuda")
    out = residual_rmsnorm_reference(x, residual, weight, eps=eps)

    # 期望结果也转为 FP32 GPU tensor
    expected = torch.tensor(expected_data, dtype=torch.float32, device="cuda")

    # 校验，rtol/atol 可以根据你的 kernel 精度微调
    torch.testing.assert_close(
        out,
        expected,
        rtol=1e-5,
        atol=1e-6
    )