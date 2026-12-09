# GGUF、Block Quantization 与误差

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

区分浮点、整数和容器布局，实测 INT4/INT8 的权重、输出和方向误差。

## 02 为什么需要这项技术

改文件布局与改数值映射是不同操作。块编码让多数矩阵变换不能用原始字节重排代替。

## 03 第一性原理

IEEE FP32 指数/尾数为 8/23 位，FP16 为 5/10，BF16 为 8/7，另各有 1 个符号位。INT4/INT8 使用整数码及尺度，实际 GGUF 混合量化可有组级参数和非均匀码表。

## 04 数学公式

qmax=2ᵇ⁻¹−1；s=max|Wblock|/qmax；q=clip(round(W/s),±qmax)；Ŵ=sq；MSE=mean((Ŵ−W)²)；Δy=X(Ŵ−W)ᵀ。

## 05 变量含义

b 为位宽，s 为块 scale，q 为整数编码，Ŵ 为去量化近似。X 决定输出误差的方向和大小。

## 06 手算例子

块 (−4,1,4) 用 INT4，s=4/7，q=(−7,2,7)，重构 (−4,8/7,4)，MSE=1/147。

## 07 张量 Shape

W [32,64]，32 元素一块，scale [64,1]，codes [64,32]，输出 [256,32]。

## 08 内存布局

模拟 INT4 的代码放在 int8 容器。GGUF 实际打包按类型读取块字节。mmap 按页映射，流式处理应按块边界对齐并校验摘要。

## 09 完整实验代码

[模型与 Hook](../src/model.py) · [数学函数](../src/geometry.py) · [评估函数](../src/evaluation.py) · [完整实验模块](../experiments/studies.py) · [可运行入口](../experiments/run.py)

当前实验函数的完整实现如下，依赖由上方完整模块导入。

```python
def quantization_study(g, previous):
    weight = torch.randn(32, 64, generator=g, dtype=torch.float64)
    inputs = torch.randn(256, 64, generator=g, dtype=weight.dtype)
    target = inputs @ weight.T
    truth = unit(torch.randn(64, generator=g, dtype=weight.dtype))
    f = truth + 0.4 * inputs[:128]
    c = -truth + 0.4 * inputs[128:]
    rows = []
    for bits in (4,8):
        fake_weight, scales, codes = symmetric_quantize(weight, bits)
        qf, _, _ = symmetric_quantize(f, bits)
        qc, _, _ = symmetric_quantize(c, bits)
        error = fake_weight - weight
        output_error = inputs @ fake_weight.T - target
        rows.append({"bits":bits, "weight_shape":list(weight.shape), "scale_shape":list(scales.shape),
                     "code_range":[int(codes.min()),int(codes.max())],
                     "weight_mse":error.square().mean().item(), "weight_cosine":F.cosine_similarity(weight.flatten(),fake_weight.flatten(),dim=0).item(),
                     "weight_max_abs_error":error.abs().max().item(), "output_rmse":output_error.square().mean().sqrt().item(),
                     "output_max_abs_error":output_error.abs().max().item(),
                     "direction_cosine":(difference_of_means(qf,qc) @ truth).item(),
                     "direction_cosine_unquantized":(difference_of_means(f,c) @ truth).item(),
                     "error_sample":error.flatten()[:256].tolist()})
    meta, inventory = None, None
    if previous and (previous / "gguf_metadata.json").is_file() and (previous / "tensor_inventory.csv").is_file():
        shards = json.loads((previous/"gguf_metadata.json").read_text())
        with (previous/"tensor_inventory.csv").open() as source:
            tensors = list(csv.DictReader(source))
        counts = Counter(row["quantization"] for row in tensors)
        meta = [{"shard":x["shard"], "architecture":x["fields"].get("general.architecture"),
                 "tensor_count":x["fields"].get("GGUF.tensor_count"),"bytes":x["file_bytes"]} for x in shards]
        inventory = {"tensor_count":len(tensors), "quantizations":dict(counts), "first_tensor":tensors[0]}
    return {"quantized":rows, "read_only_metadata":meta, "inventory":inventory}
```

## 10 代码逐段解释

只读上一项目 metadata 和 inventory，用独立随机矩阵和合成激活测权重、乘积和方向误差。

## 11 实际运行命令

```bash
bash experiments/run_mac.sh
```

该命令复跑十组。当前章节读取 outputs/metrics/09.json。远端运行参数见 [README](../README.md)。

## 12 实测输出

Mac M4 CPU · PyTorch 2.8.0 · seed 20261209。[Mac CPU JSON](../outputs/metrics/09.json) · [RTX 4090 JSON](../outputs/remote/metrics/09.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)

| 位宽 | MSE | 余弦 | 最大绝对误差 | 输出 RMSE | 估计方向余弦 |
| --- | --- | --- | --- | --- | --- |
| 4 | 0.0090703 | 0.99546 | 0.24428 | 0.75956 | 0.98635 |
| 8 | 2.7766e-05 | 0.99999 | 0.013069 | 0.042055 | 0.98596 |

真实只读库存共 912 个张量，量化类型统计 {'F32': 335, 'Q8_0': 412, 'F16': 1, 'BF16': 24, 'Q4_K': 48, 'Q5_K': 65, 'Q6_K': 25, 'IQ4_NL': 2}。

## 13 实验图表

![本节实测图](../outputs/figures/09-quantization.png)

[SVG 原图](../outputs/figures/09-quantization.svg)

## 14 结果分析

较低 MSE 不保证任意输入方向的误差小。实际库存的量化类型多，模拟结果不能当作 Q4_K 的误差。

## 15 常见错误

把 INT4 当 FP4，或把文件名里的量化类型理解为所有张量同类型。对原始量化位串做矩阵算术会破坏编码。

## 16 实际模型研究

比较量化前后的估计方向，固定层、样本、token、dtype，并检查跨子集或 seed 稳定性。

## 17 GGUF、llama.cpp 与 AI Infra

剪枝可沿专家轴复制原有量化块并更新 GGUF 元数据。一般矩阵变换跨元素运算，通常需去量化、计算、再量化。

## 18 面试问题及参考答案

为什么移动一整个专家可以复制字节，列投影却通常不能？前者保留块内编码，后者会改变块内值和尺度。

## 19 练习

给单块注入一个 20 倍离群值，再试不同 block_size，比较同一块内常规值的误差。

## 20 总结

依次检查布局、数值和行为，避免把简单模拟当产品格式。
