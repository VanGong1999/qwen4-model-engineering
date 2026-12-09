# 实验结果与证据汇总

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

复核十组实验的完整性并按证据范围解读。

## 02 为什么需要这项技术

避免用少数漂亮曲线把范围扩大到整模型或全部能力。

## 03 第一性原理

先核对设备、seed、分母和切分，再比较格点或成对样本。原始记录、派生图和文字结论分别可追踪。

## 04 数学公式

Δ_metric=metric(changed)−metric(control)；相对变化 Δ_metric/control 仅在 control 非零时有定义。

## 05 变量含义

changed/control 为同条件干预和对照。极小误差报绝对容差。

## 06 手算例子

若控制项为 0，误差从 0 变为 10⁻⁷，无法定义相对百分比。直接报告 10⁻⁷ 和 dtype。

## 07 张量 Shape

数值向量可能 [D]，词表分布 [V]，前沿数据 [35,3]，配对历史 [4,2]。

## 08 内存布局

CUDA allocator 与进程 RSS 口径不同。当前十组 CPU 和 CUDA 的 JSON 分目录保存。

## 09 完整实验代码

[完整实验入口](../experiments/run.py) · [全部实验实现](../experiments/studies.py) · [单元测试](../tests/test_lab.py) · [课程 Notebook](../notebooks/representation_engineering_lab.ipynb)

## 10 代码逐段解释

run.py 每个实验即时写 JSON，最后保存 CSV、图表和运行元信息。视觉模块加载由 JSON 生成的离线数据文件。

## 11 实际运行命令

在项目根目录执行：

~~~bash
bash experiments/run_mac.sh
bash experiments/run_mac.sh test
~~~

[纯离线网页](../visualization/index.html)。如果已有带 PyTorch 的解释器，直接用 python -m experiments.run --device cpu。

## 12 实测输出

| 项目 | Mac CPU 实测 |
| --- | --- |
| 随机 Transformer | 152,448 参数；logits [2, 12, 128] |
| Activation Capture | 整层 153,600 bytes；单 token 12,800 bytes；清理通过 |
| σ=.75 的方向误差 | 8 条/组 56.88°；512 条/组 10.58° |
| 玩具矩阵 | 原矩阵秩 8；左乘秩 8；右乘秩 7 |
| 多目标 | 35 Trials，选中 24；留出风格 0.359，留出 KL 0.186 |
| 量化输出 RMSE | INT4 0.7596；INT8 0.0421 |
| 历史安全探针 | A 4/4；C 2/4；配对差 -0.50 |
| 权限契约 | 模拟 8/8；没有实际执行任何工具 |

[Mac M4 运行日志](../outputs/logs/cpu-run.log) · [4090 运行日志](../outputs/logs/cuda-run.log) · [CUDA 单测日志](../outputs/logs/pytest-cuda.log)

## 13 实验图表

![端到端残差路线](../outputs/figures/01-residual-flow.png)

![实验前沿](../outputs/figures/08-grid-pareto.png)

## 14 结果分析

独立设备前向随机轨迹、实现和浮点误差会不同，统计相近不意味着逐值相等。合成任务不衡量真实语言生成。

## 15 常见错误

忽略零干预对照、丢弃失败样本或只写最优一次。交付漏存 seed 会降低复现性。

## 16 实际模型研究

真实模型上还需独立版本、真实任务、指标覆盖和充分样本。历史四条结果在本课只作评估读法。

## 17 GGUF、llama.cpp 与 AI Infra

macOS CPU 是稳定继续学习路径，4090 的实测日志作为另一设备证据，无需依赖剩余服务器时间。

## 18 面试问题及参考答案

测试全部通过是否保证研究假设成立？答：测试覆盖代码性质，研究结论还取决于数据和实验设计。

## 19 练习

读两套 run.json 和第 5 节结果，用表格列出 API 不变项与数值变化项。

## 20 总结

本项目的有效结论限于随机模型、玩具矩阵、模拟 broker 及四条历史记录。
