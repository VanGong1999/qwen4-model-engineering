# Representation Direction 与 PCA

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

在已知人工方向下测量 Difference of Means 的角误差及样本、噪声敏感性。

## 02 为什么需要这项技术

用高维投影比较分组前，先用已知真值检验估计器，排除图像碰巧分开的解释。

## 03 第一性原理

合成两类均值为 +u 和 −u。独立噪声在均值中部分抵消。PCA 对中心化矩阵做 SVD，寻找最大方差轴，无需标签。

## 04 数学公式

x⁺=u+ε⁺，x⁻=−u+ε⁻；d̂=normalize(μ⁺−μ⁻)；θ=arccos(clip(d̂·u,−1,1))；Varᵢ=sᵢ²/(N−1)。

## 05 变量含义

u 为单位真值，ε 的各维标准差是 σ，μ 是样本均值。θ 用角度汇报，sᵢ 为中心化样本矩阵奇异值。

## 06 手算例子

Formal 为 (2,1)、(2,−1)，Casual 为 (−2,1)、(−2,−1)。均值差 (4,0)，单位化为 (1,0)。与真值余弦 1，夹角 0°。

## 07 张量 Shape

每组 [32,n,64]，第 0 轴为重复。均值沿 n 轴得到 [32,64]。PCA [256,64]，保存每组 [32,2] 散点。

## 08 内存布局

n=512 时每组 float64 样本占 8 MiB。真实模型的样本、token 和层要显式对齐，不能把 padding 当数据。

## 09 完整实验代码

[模型与 Hook](../src/model.py) · [数学函数](../src/geometry.py) · [评估函数](../src/evaluation.py) · [完整实验模块](../experiments/studies.py) · [可运行入口](../experiments/run.py)

当前实验函数的完整实现如下，依赖由上方完整模块导入。

```python
def direction_study(g):
    truth = unit(torch.randn(64, generator=g, dtype=torch.float64))
    rows = []
    for noise in (0.25, 0.75, 1.5, 3.0):
        for n in (8, 32, 128, 512):
            # Independent trials in the leading dimension. "n" is per group.
            formal = truth + noise * torch.randn(32, n, 64, generator=g, dtype=truth.dtype)
            casual = -truth + noise * torch.randn(32, n, 64, generator=g, dtype=truth.dtype)
            estimated = difference_of_means(formal, casual)
            cosine = (estimated * truth).sum(dim=-1).clamp(-1, 1)
            degrees = torch.rad2deg(cosine.acos())
            bounds = torch.quantile(degrees, torch.tensor([0.1, 0.9], dtype=degrees.dtype))
            rows.append({"samples_per_group": n, "noise": noise, "trials": len(cosine),
                         "cosine_mean": cosine.mean().item(), "angle_mean_deg": degrees.mean().item(),
                         "q10_deg": bounds[0].item(), "q90_deg": bounds[1].item()})
    f = truth + 0.75 * torch.randn(128, 64, generator=g, dtype=truth.dtype)
    c = -truth + 0.75 * torch.randn(128, 64, generator=g, dtype=truth.dtype)
    pooled = torch.cat([f, c])
    center = pooled.mean(dim=0)
    axes, variance = pca(pooled)
    return {"grid": rows, "pca_first_component_abs_cosine": abs((axes[0] * truth).sum().item()),
            "pca_top_variance_ratio": (variance[:2] / variance.sum()).tolist(),
            "pca_formal_2d": ((f[:32] - center) @ axes[:2].T).tolist(),
            "pca_casual_2d": ((c[:32] - center) @ axes[:2].T).tolist()}
```

## 10 代码逐段解释

固定 seed 植入真值，对 4×4 组合各跑 32 次。角度保存均值及 10/90 分位；第二组数据用于中心化 PCA。

## 11 实际运行命令

```bash
bash experiments/run_mac.sh
```

该命令复跑十组。当前章节读取 outputs/metrics/03.json。远端运行参数见 [README](../README.md)。

## 12 实测输出

Mac M4 CPU · PyTorch 2.8.0 · seed 20261209。[Mac CPU JSON](../outputs/metrics/03.json) · [RTX 4090 JSON](../outputs/remote/metrics/03.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)

| 噪声 σ | 每组 n | 平均余弦 | 平均角度 ° | 第 10–90 分位 ° |
| --- | --- | --- | --- | --- |
| 0.25 | 8 | 0.89502 | 26.391 | 23.399–29.465 |
| 0.25 | 32 | 0.97148 | 13.691 | 12.701–15.036 |
| 0.25 | 128 | 0.99194 | 7.2435 | 6.1893–8.0299 |
| 0.25 | 512 | 0.99814 | 3.4772 | 3.0231–3.8714 |
| 0.75 | 8 | 0.54421 | 56.879 | 49.529–62.521 |
| 0.75 | 32 | 0.80707 | 35.965 | 30.044–41.315 |
| 0.75 | 128 | 0.93682 | 20.384 | 18.247–23.155 |
| 0.75 | 512 | 0.98289 | 10.582 | 9.5566–11.235 |
| 1.5 | 8 | 0.2813 | 73.513 | 62.978–83.461 |
| 1.5 | 32 | 0.54888 | 56.563 | 50.727–62.47 |
| 1.5 | 128 | 0.79291 | 37.376 | 32.503–42.388 |
| 1.5 | 512 | 0.93761 | 20.236 | 17.773–22.802 |
| 3.0 | 8 | 0.12735 | 82.633 | 74.516–90.928 |
| 3.0 | 32 | 0.29306 | 72.826 | 66.577–80.944 |
| 3.0 | 128 | 0.57648 | 54.561 | 47.68–63.955 |
| 3.0 | 512 | 0.79537 | 37.12 | 32.767–42.809 |

首个主方向与植入真值的绝对余弦为 0.90075。

## 13 实验图表

![本节实测图](../outputs/figures/03-direction-error.png)

[SVG 原图](../outputs/figures/03-direction-error.svg)

## 14 结果分析

均值差噪声每坐标方差 2σ²/n，维数高时总噪声累积。主成分方向符号可反转，比较 PCA 时用绝对余弦。

## 15 常见错误

混用每组数与总数会产生双倍偏差。零均值差无法单位化。先用测试集挑方向，再在同一批报告会偏乐观。

## 16 实际模型研究

Formal/Casual 是人工标签。真实表征会受到分布、位置和任务混杂。参见 [Zou 等人的 RepE](https://arxiv.org/abs/2310.01405)。

## 17 GGUF、llama.cpp 与 AI Infra

方向估计可以按层流式累计 count、sum 和平方和。量化、计算 dtype 和观察设备都会改变估计误差。

## 18 面试问题及参考答案

DoM 与 PCA 的差别？前者用标签和组均值，后者找最大方差方向，垂直的大方差噪声也可能支配 PCA。

## 19 练习

在与 u 垂直的方向加入大方差无标签噪声，比较 PCA 与 DoM 的余弦。

## 20 总结

人工真值检验估计器，独立留出数据检验行为解释。
