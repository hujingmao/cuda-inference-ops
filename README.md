
# CUDA Inference Operators

基于 C++17、CUDA 和 PyTorch 实现的推理算子库。

## 当前进度

- [x] FP32 Residual Add + RMSNorm PyTorch 参考实现
- [x] FP32 CUDA Residual Add Kernel
- [x] ctypes 动态库接入
- [x] pytest 正确性与边界测试
- [x] 行级 FP32 CUDA RMSNorm Kernel
- [x] FP32 Residual Add + RMSNorm 拆分 CUDA 基线
- [ ] 融合 Kernel
- [ ] PyTorch 自定义算子注册
- [ ] Benchmark 与 Profiling

## 开发环境

| 组件 | 版本 |
|---|---|
| GPU | RTX 4070 Laptop GPU 8 GB |
| CUDA Toolkit | 13.5.37 |
| CMake | 4.2.3 |
| G++ | 15.2.0 |
| Python | 3.14.4 |
| PyTorch | 2.16.0+cu132 |
| pytest | 9.2.0 |

## 构建

需要 CMake 3.24+、CUDA Toolkit 和兼容的 C++ 编译器。以下命令在仓库根目录执行，`89` 对应上表 GPU 的架构。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build
```

## 测试

构建完成后，在已安装 CUDA 版 PyTorch 和 pytest 的 Python 虚拟环境中运行。测试需要可用的 NVIDIA GPU。

```bash
source .venv/bin/activate
python -m pytest -v
```

WSL2 上使用 RTX 4070 Laptop GPU 复验，CMake Release / `sm_89` 构建成功，动态库导出 `rmsnorm_fp32`。完整回归为 **18 passed, 1 warning**（PyTorch 参考 5 项、CUDA Residual Add 5 项、拆分 CUDA 基线 8 项）。警告来自 PyTorch 初始化时缺少 NumPy。拆分基线测试覆盖单行、多行、宽度 127/128/129、跨步宽度 257/1024、全零输入和非均匀权重。

## 实现说明

Residual Add Kernel 通过全局线程索引实现 FP32
逐元素加法，并使用边界检查保护非整齐输入。

RMSNorm Kernel 每个 Block 用 128 个线程处理一行。线程分段累加平方和，再用 Shared Memory 做树形归约，同步后应用逆 RMS 和逐列权重。拆分路径把 Residual Add 的输出保存在中间张量中，再交给 RMSNorm。

`cuda_ops.py` 提供 `residual_add_cuda()`、`rmsnorm_cuda()` 和 `residual_rmsnorm_split_cuda()`。Python 接口通过 ctypes 传递 PyTorch Tensor 的显存地址，并在 PyTorch 当前 CUDA Stream 上启动 Kernel。示例可在上述虚拟环境中从仓库根目录运行。

```python
import torch
from cuda_ops import residual_rmsnorm_split_cuda

x = torch.randn(3, 257, device="cuda", dtype=torch.float32)
residual = torch.randn_like(x)
weight = torch.ones(x.shape[1], device=x.device, dtype=x.dtype)
y = residual_rmsnorm_split_cuda(x, residual, weight)
print(y.shape)
```

## 当前限制与性能

- CUDA 接口要求同一设备上的连续 FP32 张量。`x` 与 `residual` 为同形的非空二维张量，`weight` 为与列数一致的一维张量。
- Kernel 使用 32 位整数索引。RMSNorm 的维度校验未约束 `row * hidden + col` 和跨步更新的取值范围，Residual Add 的网格上取整也有整数溢出风险。超大尺寸未验证。
- 现有拆分实现将用于对比后续的融合 Kernel。本仓库尚无 Benchmark 或 Profiling 结果。
