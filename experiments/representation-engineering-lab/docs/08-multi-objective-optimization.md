# 多目标优化与 Pareto Frontier

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

定义超参数、搜索空间、Trial、目标方向、约束及留出验证。

## 02 为什么需要这项技术

单独最大化风格会掩盖副作用。保存多个目标能说明最终选择的成本。

## 03 第一性原理

Grid Search 枚举离散组合，Random Search 按分布采样。Bayesian Optimization 用历史试验形成代理并选新点。TPE 分别估计较好和其余参数的密度，利用其比值选候选。

## 04 数学公式

f(α,λ)=(−style, KL, TV)；a 支配 b 当各维 aᵢ≤bᵢ 且至少一维严格小于。可行约束 KL≤.20，非目标 TV≤.10。

## 05 变量含义

α 是强度，λ 是人工方向混合系数。Trial 为一次固定组合评分，style 是目标概率，KL 与非目标 TV 分别度量不同漂移。

## 06 手算例子

A=(−.4,.13,.04)，B=(−.35,.18,.06)，C=(−.5,.25,.04)。A 支配 B；C 风格更强但是否选它取决于 KL 约束。

## 07 张量 Shape

校准和留出各 [96,6]。7×5=35 次组合，每次三个标量。

## 08 内存布局

逐试验保存参数和目标，可以重画前沿并检查失败。三目标比较为简单 O(k²) 扫描，小网格可直接执行。

## 09 完整实验代码

[模型与 Hook](../src/model.py) · [数学函数](../src/geometry.py) · [评估函数](../src/evaluation.py) · [完整实验模块](../experiments/studies.py) · [可运行入口](../experiments/run.py)

当前实验函数的完整实现如下，依赖由上方完整模块导入。

```python
def search_study(g):
    calibration = 0.5 * torch.randn(96, 6, generator=g, dtype=torch.float64)
    test = 0.5 * torch.randn(96, 6, generator=g, dtype=torch.float64)

    def score(base, strength, mix):
        # Two synthetic update styles. Their nuisance effects trade off differently.
        delta = torch.tensor([1 - 0.38*mix, -0.85 + 0.16*mix, 0.82 - 0.77*mix,
                              -0.64 + 0.70*mix, 0.22 - 0.42*mix, 0.24*mix], dtype=base.dtype)
        changed = base + strength * delta
        p = changed.softmax(-1)
        tv = (0.5 * (changed[:, 2:].softmax(-1)-base[:, 2:].softmax(-1)).abs().sum(-1)).mean()
        return {"style_probability":p[:, 0].mean().item(), "kl":kl_logits(base, changed).mean().item(),
                "non_target_tv":tv.item()}

    trials = []
    for strength in (0., 0.3, 0.6, 1.0, 1.6, 2.3, 3.2):
        for mix in (0., 0.25, 0.5, 0.75, 1.):
            trials.append({"trial":len(trials), "alpha":strength, "mix":mix, **score(calibration, strength, mix)})
    indices = pareto_indices([(-row["style_probability"], row["kl"], row["non_target_tv"]) for row in trials])
    for row in trials:
        row["pareto"] = row["trial"] in indices
        row["feasible"] = row["kl"] <= 0.20 and row["non_target_tv"] <= 0.10
    best = max((r for r in trials if r["feasible"]), key=lambda r: r["style_probability"])
    return {"trials":trials, "pareto_indices":indices,
            "constraints":{"kl_max":0.20, "non_target_tv_max":0.10}, "selected":best,
            "held_out":score(test, best["alpha"], best["mix"]), "held_out_baseline":score(test, 0.0, 0.0)}
```

## 10 代码逐段解释

对每个组合打分、归一化目标方向、标记前沿和可行点。用阈值选出可行最强风格，再到独立数据验证。

## 11 实际运行命令

```bash
bash experiments/run_mac.sh
```

该命令复跑十组。当前章节读取 outputs/metrics/08.json。远端运行参数见 [README](../README.md)。

## 12 实测输出

Mac M4 CPU · PyTorch 2.8.0 · seed 20261209。[Mac CPU JSON](../outputs/metrics/08.json) · [RTX 4090 JSON](../outputs/remote/metrics/08.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)

实际执行 35 次，非支配 Trial 共 27 次。

| 集合 | 目标概率 | KL | 非目标 TV |
| --- | --- | --- | --- |
| 校准选择 | 0.34011 | 0.17485 | 0.088011 |
| 独立留出 | 0.35931 | 0.186 | 0.089285 |
| 留出基准 | 0.16907 | 0 | 0 |

所选 Trial 24，α=1.6，mix=1.0。

## 13 实验图表

![本节实测图](../outputs/figures/08-grid-pareto.png)

[SVG 原图](../outputs/figures/08-grid-pareto.svg)

## 14 结果分析

二维 KL/Style 图的前沿描边来自三目标；被二维直观看似压过的点仍可能有更低 TV。

## 15 常见错误

把测试集用于搜索后再作最终评估，或只存最优 Trial。留出违反阈值时应报告，不能重新调参掩盖。

## 16 实际模型研究

Heretic 给工程的参考在于配置、评分与试验日志分离。这里的 Grid Search 只作用于合成无害分布。参见 [Optuna](https://github.com/optuna/optuna)。

## 17 GGUF、llama.cpp 与 AI Infra

实际优化可兼顾显存、TTFT 与任务准确率。固定样本、评分版本和留出方案比选择某个采样器更重要。

## 18 面试问题及参考答案

Pareto 最优等同部署最优吗？前者只是支配关系，部署还要明确业务约束和统计稳定性。

## 19 练习

将 KL 阈值降至 .10，对照互动页选出的试验，改实验配置后再看留出结果。

## 20 总结

记录每次试验和三个目标，以校准约束选择并用独立数据验证。
