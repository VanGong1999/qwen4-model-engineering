# Vector Projection 与正交分解

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

从点积推导投影，并验证二维、三维和高维浮点计算。

## 02 为什么需要这项技术

删除一个坐标成分和测量方向漂移共用同一个几何算子。

## 03 第一性原理

把平行分量写为 cû，由 (x−cû)·û=0 解出 c。ûûᵀ 的像空间只有 u 的张成方向。

## 04 数学公式

‖x‖₂=√Σxᵢ²；cosθ=(x·u)/(‖x‖‖u‖)；x∥=(x·û)û；x⊥=(I−ûûᵀ)x；‖x‖²=‖x∥‖²+‖x⊥‖²。

## 05 变量含义

x 是被分解向量，û 为单位轴，I 为 D 阶单位矩阵。正交补投影秩 D−1，特征值为 0 一次、1 共 D−1 次。

## 06 手算例子

x=(3,4)，û=(1,1)/√2。x∥=(3.5,3.5)，x⊥=(−0.5,0.5)。平方范数 24.5+0.5=25。

## 07 张量 Shape

x 与 û 各 [D]，P⊥ [D,D]，D=2、3、64、256；比较 float32 与 float64。

## 08 内存布局

显示完整投影矩阵需 D² 元素。仅求 x⊥ 可用一次点积加缩放，时间/附加空间 O(D)。256² 个 float64 占 512 KiB。

## 09 完整实验代码

[模型与 Hook](../src/model.py) · [数学函数](../src/geometry.py) · [评估函数](../src/evaluation.py) · [完整实验模块](../experiments/studies.py) · [可运行入口](../experiments/run.py)

当前实验函数的完整实现如下，依赖由上方完整模块导入。

```python
def projection_study(g):
    rows = []
    for size in (2, 3, 64, 256):
        x = torch.randn(size, generator=g, dtype=torch.float64)
        v = unit(torch.randn(size, generator=g, dtype=torch.float64))
        for dtype in (torch.float32, torch.float64):
            xd, vd = x.to(dtype), v.to(dtype)
            parallel, perpendicular = project(xd, vd)
            projector = orthogonal_projector(vd)
            rank_one = torch.outer(vd, vd)
            row = {
                "dimensions": size, "dtype": str(dtype), "original_norm": xd.norm().item(),
                "parallel_norm": parallel.norm().item(), "perpendicular_norm": perpendicular.norm().item(),
                "orthogonality_error": abs((perpendicular @ vd).item()),
                "pythagoras_error": abs((xd.square().sum() - parallel.square().sum() - perpendicular.square().sum()).item()),
                "symmetry_error": (projector - projector.T).abs().max().item(),
                "idempotence_error": (projector @ projector - projector).abs().max().item(),
                "rank": int(torch.linalg.matrix_rank(projector)),
                "removed_rank": int(torch.linalg.matrix_rank(rank_one)),
                "selected_eigenvalues": torch.linalg.eigvalsh(projector)[[0, -1]].tolist(),
            }
            if size <= 3:
                row.update(x=xd.tolist(), direction=vd.tolist(), parallel=parallel.tolist(), perpendicular=perpendicular.tolist())
            rows.append(row)
    return {"checks": rows}
```

## 10 代码逐段解释

project 先归一化再施加点积。显式投影矩阵用于检验对称、幂等、秩与特征值。实验还核对范数和勾股恒等式。

## 11 实际运行命令

```bash
bash experiments/run_mac.sh
```

该命令复跑十组。当前章节读取 outputs/metrics/04.json。远端运行参数见 [README](../README.md)。

## 12 实测输出

Mac M4 CPU · PyTorch 2.8.0 · seed 20261209。[Mac CPU JSON](../outputs/metrics/04.json) · [RTX 4090 JSON](../outputs/remote/metrics/04.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)

| D | dtype | ‖x‖ | ‖x∥‖ | ‖x⊥‖ | 正交残差 | 幂等误差 | 秩 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | torch.float32 | 0.55777 | 0.011775 | 0.55765 | 1.4901e-08 | 8.9407e-08 | 1 |
| 2 | torch.float64 | 0.55777 | 0.011775 | 0.55765 | 0 | 6.9389e-17 | 1 |
| 3 | torch.float32 | 1.2623 | 0.35779 | 1.2106 | 7.4506e-09 | 8.9407e-08 | 2 |
| 3 | torch.float64 | 1.2623 | 0.35779 | 1.2106 | 5.5511e-17 | 1.1102e-16 | 2 |
| 64 | torch.float32 | 6.531 | 0.33528 | 6.5224 | 1.4901e-08 | 3.5763e-07 | 63 |
| 64 | torch.float64 | 6.531 | 0.33528 | 6.5224 | 1.1102e-16 | 5.5511e-16 | 63 |
| 256 | torch.float32 | 15.09 | 1.7428 | 14.989 | 5.9605e-08 | 8.9407e-07 | 255 |
| 256 | torch.float64 | 15.09 | 1.7428 | 14.989 | 6.9389e-16 | 1.2212e-15 | 255 |

## 13 实验图表

![本节实测图](../outputs/figures/04-orthogonal-projection.png)

[SVG 原图](../outputs/figures/04-orthogonal-projection.svg)

## 14 结果分析

分析 dtype 对正交点积和幂等误差的影响。交互几何坐标轴按等长单位显示，三维数值用相同实验的 PNG/SVG。

## 15 常见错误

对未归一化 u 直接用 (x·u)u 会错 ‖u‖²，float32 下不能用绝对相等判断正交。

## 16 实际模型研究

多个方向先构造正交基 Q。叠加非正交 rank-1 投影一般不满足幂等。

## 17 GGUF、llama.cpp 与 AI Infra

在 GGUF 中矩阵数值和物理字节是不同层，投影约束无法代替块布局校验。

## 18 面试问题及参考答案

为什么投影两次和一次一样？第一次后输入已在正交补，第二次平行分量为零。

## 19 练习

在交互页把 x 设成平行、反向平行、垂直；再给 256 维两种精度选数值容差。

## 20 总结

确定空间、单位长度与 dtype，再核验对称、幂等和范数关系。
