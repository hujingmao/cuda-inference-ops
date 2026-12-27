
# CUDA Inference Operators

基于 C++17、CUDA 和 PyTorch 实现的推理算子库。

## 当前进度

- [x] FP32 Residual Add + RMSNorm PyTorch 参考实现
- [x] FP32 CUDA Residual Add Kernel
- [x] ctypes 动态库接入
- [x] pytest 正确性与边界测试
- [ ] FP32 CUDA RMSNorm Kernel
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

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build
```

## 测试

在已安装上述依赖的 Python 虚拟环境中执行：

```bash
source .venv/bin/activate
python -m pytest -v
```

当前测试结果：10 passed。

## 实现说明

Residual Add Kernel 通过全局线程索引实现 FP32
逐元素加法，并使用边界检查保护非整齐输入。

Python 接口通过 ctypes 传递 PyTorch Tensor 的显存地址，
使用 PyTorch 当前 CUDA Stream 启动 Kernel。

已验证 128 和 256 线程/Block 两种启动配置的数值正确性。
