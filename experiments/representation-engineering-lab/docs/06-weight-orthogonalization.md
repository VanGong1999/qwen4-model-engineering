# 玩具 Linear 的 Weight Orthogonalization

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

区分输入和输出空间，验证左乘、右乘、Bias、Rank-1 Update 和奇异值。

## 02 为什么需要这项技术

相同权重 Shape 或 rank 也可能失去某个输出坐标，必须验证变换作用所在的空间。

## 03 第一性原理

y=Wx+b。投掉输出方向时在左边作用并变换 Bias；输入只保留正交成分时在右边作用，Bias 不参与输入映射。

## 04 数学公式

Wout=Pout W=W−u(uᵀW)，bout=Pout b；Win=W Pin=W−(Wv)vᵀ；P=I−ddᵀ。

## 05 变量含义

W 为 [M,N]，u∈ℝᴹ、v∈ℝᴺ 为单位轴，b∈ℝᴹ。外积更新秩至多为 1，Frobenius Norm 是元素平方和开根。

## 06 手算例子

W=[[1,2],[3,4]]。u=e₁ 时左乘后第一行归零，v=e₁ 右乘后第一列归零。b=(1,1) 左乘变 (0,1)，右乘仍 (1,1)。

## 07 张量 Shape

W [12,8]，b [12]，输入 [256,8]，输出 [256,12]，Pout [12,12]，Pin [8,8]。

## 08 内存布局

nn.Linear 权重按 [out,in] 存储，批次在前做 XWᵀ+b。保留原始副本和两种独立输出，用 float64 检查误差。

## 09 完整实验代码

[模型与 Hook](../src/model.py) · [数学函数](../src/geometry.py) · [评估函数](../src/evaluation.py) · [完整实验模块](../experiments/studies.py) · [可运行入口](../experiments/run.py)

当前实验函数的完整实现如下，依赖由上方完整模块导入。

```python
def weight_study(g):
    # No existing model instance is accepted by this experiment.
    layer = nn.Linear(8, 12, bias=True, dtype=torch.float64)
    weight, bias = layer.weight.detach().clone(), layer.bias.detach().clone()
    x = torch.randn(256, 8, generator=g, dtype=weight.dtype)
    u = unit(torch.randn(12, generator=g, dtype=weight.dtype))
    v = unit(torch.randn(8, generator=g, dtype=weight.dtype))
    left, right = orthogonal_projector(u), orthogonal_projector(v)
    rows = []
    original = x @ weight.T + bias
    for variant, w, b in (("original", weight, bias), ("output_left", left @ weight, left @ bias),
                          ("input_right", weight @ right, bias)):
        output = x @ w.T + b
        values = torch.linalg.svdvals(w)
        expected = original @ left if variant == "output_left" else (x @ right) @ weight.T + bias if variant == "input_right" else original
        rows.append({
            "variant": variant, "shape": list(w.shape), "rank": int(torch.linalg.matrix_rank(w)),
            "delta_rank": int(torch.linalg.matrix_rank(w-weight, atol=1e-12)),
            "frobenius": w.norm().item(), "max_identity_error": (output-expected).abs().max().item(),
            "singular_values": values.tolist(), "output_along_u_rms": (output @ u).square().mean().sqrt().item(),
            "output_norm_mean": output.norm(dim=-1).mean().item(),
            "output_norm_quantiles": torch.quantile(output.norm(dim=-1), torch.tensor([0.1,0.5,0.9], dtype=x.dtype)).tolist(),
        })
    return {"variants": rows, "input_annihilation_error": ((weight @ right) @ v).abs().max().item(),
            "original_layer_weights_unchanged": torch.equal(layer.weight, weight), "output_count": len(x)}
```

## 10 代码逐段解释

随机 Linear 的参数通过 detach/clone 读取；记录三种矩阵的 SVD、输出范数分位、目标坐标和恒等式误差。

## 11 实际运行命令

```bash
bash experiments/run_mac.sh
```

该命令复跑十组。当前章节读取 outputs/metrics/06.json。远端运行参数见 [README](../README.md)。

## 12 实测输出

Mac M4 CPU · PyTorch 2.8.0 · seed 20261209。[Mac CPU JSON](../outputs/metrics/06.json) · [RTX 4090 JSON](../outputs/remote/metrics/06.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)

| 变换 | Shape | 秩 | 更新秩 | Frobenius | u 坐标 RMS | 输出恒等式误差 |
| --- | --- | --- | --- | --- | --- | --- |
| original | [12, 8] | 8 | 0 | 2.0132 | 0.43325 | 0 |
| output_left | [12, 8] | 8 | 1 | 1.9615 | 9.7612e-17 | 8.8818e-16 |
| input_right | [12, 8] | 7 | 1 | 1.889 | 0.39531 | 8.8818e-16 |

原始权重保持一致 True。输入方向消除误差 3.4694e-17。

## 13 实验图表

![本节实测图](../outputs/figures/06-weight-map.png)

[SVG 原图](../outputs/figures/06-weight-map.svg)

## 14 结果分析

左乘后 12 维输出少一个方向仍可保持秩 8。右乘让指定输入轴进入零空间，在本例的满列秩权重下降为 7。

## 15 常见错误

漏掉 Bias 会留下方向残量。使用转置后的视觉行容易搞反乘法侧；极小奇异值按显式阈值判秩。

## 16 实际模型研究

谱和坐标是局部性质。同样的范数变化可能触及完全不同的下游功能。

## 17 GGUF、llama.cpp 与 AI Infra

量化分块下通用数值变换要重算块编码。部署验收同时检查形状、布局、算子及输出精度。

## 18 面试问题及参考答案

输出投影不降 rank 就表示无效吗？输出空间有余量时像仍可保持同维，但指定投影方向已经被消去。

## 19 练习

令 W=[I₈;0]，分别令 u 落在前 8 维或最后 4 维，先预测秩再计算。

## 20 总结

矩阵乘法侧由空间决定，Bias 属于输出空间。
