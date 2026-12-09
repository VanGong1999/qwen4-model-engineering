# Softmax、Entropy 和 KL Divergence

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

推导交叉熵与 KL，明确顺序、Temperature 和数值稳定性。

## 02 为什么需要这项技术

即便 argmax 一致，概率仍可能漂移。KL 提供任务评分以外的分布诊断。

## 03 第一性原理

Softmax 将 logits 映射到概率单纯形。Entropy 是用原分布编码，Cross Entropy 用候选编码原分布。二者相减是 KL。

## 04 数学公式

pᵢ=exp(zᵢ/T)/Σexp(zⱼ/T)；H(P)=−Σpᵢlog pᵢ；H(P,Q)=−Σpᵢlog qᵢ；KL(P‖Q)=Σpᵢ(log pᵢ−log qᵢ)。

## 05 变量含义

z 为 logits，T>0，pᵢ/qᵢ 是同一类别概率。自然对数下单位为 nats，交换 P/Q 会换加权分布。

## 06 手算例子

P=(.5,.5)，Q=(.75,.25)。H(P)≈.693，H(P,Q)≈.837，KL(P‖Q)≈.144，KL(Q‖P)≈.131。

## 07 张量 Shape

单次 logits [4]，沿类别求和为标量；批量 [B,T,V] 得 [B,T]。

## 08 内存布局

log_softmax 避免先 softmax 后 log 的下溢。实用系统可逐 token 汇总，避免保存所有词表输出。

## 09 完整实验代码

[模型与 Hook](../src/model.py) · [数学函数](../src/geometry.py) · [评估函数](../src/evaluation.py) · [完整实验模块](../experiments/studies.py) · [可运行入口](../experiments/run.py)

当前实验函数的完整实现如下，依赖由上方完整模块导入。

```python
def kl_study():
    reference = torch.tensor([0.5, 0.0, 0.2, -0.3], dtype=torch.float64)
    axis = torch.tensor([1., -1., 0.2, 0.], dtype=reference.dtype)
    rows = []
    for t in (0.5, 1.0, 2.0, 4.0):
        for alpha in (0., 0.1, 0.25, 0.5, 1., 2., 4.):
            changed = reference + alpha * axis
            p, q = (reference / t).softmax(-1), (changed / t).softmax(-1)
            rows.append({"temperature":t, "alpha":alpha,
                         "p":p.tolist(), "q":q.tolist(), "style_probability":q[0].item(),
                         "entropy":-(p * (reference/t).log_softmax(-1)).sum().item(),
                         "cross_entropy":-(p * (changed/t).log_softmax(-1)).sum().item(),
                         "kl_forward":kl_logits(reference, changed, t).item(),
                         "kl_reverse":kl_logits(changed, reference, t).item()})
    return {"distribution_sweep": rows, "base_logits": reference.tolist()}
```

## 10 代码逐段解释

在相同温度下为基准及干预计算概率，扫描 α×T，记录双向 KL、H、交叉熵、目标概率。

## 11 实际运行命令

```bash
bash experiments/run_mac.sh
```

该命令复跑十组。当前章节读取 outputs/metrics/07.json。远端运行参数见 [README](../README.md)。

## 12 实测输出

Mac M4 CPU · PyTorch 2.8.0 · seed 20261209。[Mac CPU JSON](../outputs/metrics/07.json) · [RTX 4090 JSON](../outputs/remote/metrics/07.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)

| T | α | Entropy | Cross Entropy | KL 正向 | KL 反向 | 目标概率 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 0 | 1.2323 | 1.2323 | 0 | 0 | 0.47201 |
| 0.5 | 0.1 | 1.2323 | 1.2426 | 0.010254 | 0.0098313 | 0.53204 |
| 0.5 | 2 | 1.2323 | 3.1067 | 1.8744 | 0.63976 | 0.97448 |
| 0.5 | 4 | 1.2323 | 5.6811 | 4.4488 | 0.7434 | 0.99902 |
| 1 | 0 | 1.3449 | 1.3449 | 0 | 0 | 0.35757 |
| 1 | 0.1 | 1.3449 | 1.3476 | 0.002706 | 0.0026731 | 0.38655 |
| 1 | 2 | 1.3449 | 2.1292 | 0.7843 | 0.4965 | 0.81867 |
| 1 | 4 | 1.3449 | 3.5797 | 2.2348 | 0.86423 | 0.96281 |
| 2 | 0 | 1.3757 | 1.3757 | 0 | 0 | 0.30213 |
| 2 | 0.1 | 1.3757 | 1.3764 | 0.00066449 | 0.00066178 | 0.31553 |
| 2 | 2 | 1.3757 | 1.6132 | 0.23742 | 0.20273 | 0.57513 |
| 2 | 4 | 1.3757 | 2.187 | 0.81131 | 0.54708 | 0.78201 |
| 4 | 0 | 1.3836 | 1.3836 | 0 | 0 | 0.27556 |
| 4 | 0.1 | 1.3836 | 1.3838 | 0.00016287 | 0.0001626 | 0.2819 |
| 4 | 2 | 1.3836 | 1.4462 | 0.062573 | 0.059341 | 0.40931 |
| 4 | 4 | 1.3836 | 1.6196 | 0.23594 | 0.20515 | 0.54422 |

## 13 实验图表

![本节实测图](../outputs/figures/07-kl-divergence.png)

[SVG 原图](../outputs/figures/07-kl-divergence.svg)

## 14 结果分析

分别比较 α=0、小扰动、大扰动与同强度下不同 T。平均低 KL 可能掩盖稀有事件和未纳入的数据。

## 15 常见错误

混淆库函数所需的 log probability 顺序。用 KL 一项推断完整语言能力，忽略自回归轨迹偏离。

## 16 实际模型研究

真实模型要结合任务、域、位置、生成质量与可信区间，多观察长尾和回归。

## 17 GGUF、llama.cpp 与 AI Infra

评估 GGUF 量化可同期记录逐 token KL、任务指标及 TTFT/Decode。性能取决于计算 kernel 和设备。

## 18 面试问题及参考答案

KL 为何不对称？P‖Q 由 P 给事件加权，Q‖P 由 Q 加权，放大的是不同错误。

## 19 练习

为 logits 每项加同一常数，验证 Softmax 不变。比较 α=.1 与 4 是否只影响一个 token。

## 20 总结

先固定分布与计量轴，用日志空间避免下溢，并配合任务评估。
