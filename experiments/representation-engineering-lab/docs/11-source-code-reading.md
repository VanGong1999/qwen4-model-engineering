# 论文与开源实现阅读

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

核实论文、许可证和仓库，拆解可重用的软件工程结构。

## 02 为什么需要这项技术

论文命题、代码实现和本项目读数回答不同问题，溯源可防止把一处结论外推。

## 03 第一性原理

| 来源 | 已核实的版本与许可 | 阅读重点 |
| --- | --- | --- |
| [Arditi 等，Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) | v3（2024-10-30）；[arXiv 非排他分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | 论文在其测试的 13 个聊天模型中研究到拒答与一个方向的关系。真实安全行为、迁移与能力影响须以论文设置解读。 |
| [Zou 等，Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405) | v4（2025-03-03）；[arXiv 非排他分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | 群体级表征的读取与控制、对比数据的构造和解释局限。 |
| [Panickssery 等，Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) | v4（2024-07-05）；[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 对比激活均值和运行时加法；评估范围为所用模型、任务和采样设置。 |
| [Heretic](https://github.com/p-e-w/heretic) | 仓库存在并标记归档；[AGPL-3.0-or-later 的源码声明](https://github.com/p-e-w/heretic/blob/master/src/heretic/config.py) | 配置、评分器、试验调度和退化度量属于独立接口。 |
| [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | 仓库存在，MIT | [Hook 系统](https://github.com/TransformerLensOrg/TransformerLens/blob/main/docs/source/content/hook_system.md) 中的命名观察点及 ActivationCache。 |
| [Optuna](https://github.com/optuna/optuna) | 仓库存在，MIT | Study、Trial、参数采样、目标方向和 [Pareto 前沿](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html)。 |

读 Heretic 源码时，从 [main.py](https://github.com/p-e-w/heretic/blob/master/src/heretic/main.py) 确认配置进入试验调度及 Journal 存储。再读 [config.py](https://github.com/p-e-w/heretic/blob/master/src/heretic/config.py)，区分参数空间和评分函数配置。到 [Evaluator](https://github.com/p-e-w/heretic/blob/master/src/heretic/evaluator.py) 看评分器独立声明最小化、最大化或仅报告，以及如何将评分回传到 Study。最后只读 [Modifier 接口](https://github.com/p-e-w/heretic/blob/master/src/heretic/modifier.py) 的职责边界。源码来自归档后可访问页面，本项目不安装、不执行其真实行为修改流程。把可复用工程思想迁移到人工风格任务，记录目标分数、分布 KL、非目标 TV 和留出表现；这不构成对 Heretic 实际能力表现的复测。

## 04 数学公式

工程数据流为 Config → Trial → Score[] → Constraint/Pareto → Report。

## 05 变量含义

Config 表示输入与实现选择，Trial 保存一次候选参数与 seed，Score[] 保存同一候选的多项指标。

## 06 手算例子

候选甲风格 .4、KL .13、TV .04；乙 .35、.18、.06。甲在三项均更好，乙被支配。若评分器只记录参数，无从验证该判断。

## 07 张量 Shape

源码读出以 [B,T,D] 为例；评分每个 Trial 产生 [3]，35 次构成 [35,3] 的结果表。

## 08 内存布局

阅读实现时关注是否缓存全 logits 或只保存标量。日志与模型缓存分别管理，便于恢复和对照。

## 09 完整实验代码

[完整实验入口](../experiments/run.py) · [全部实验实现](../experiments/studies.py) · [单元测试](../tests/test_lab.py) · [课程 Notebook](../notebooks/representation_engineering_lab.ipynb)

## 10 代码逐段解释

本实现以 JSON 配置和五个工具函数拆分实验，search_study 用小网格替代外部依赖。保存真实结果和留出。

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

![试验记录及 Pareto](../outputs/figures/08-grid-pareto.svg)

## 14 结果分析

历史论文报告的拒答、激活控制结果归属原作者。当前机测为十个合成实验以及旧四条探针的统计。

## 15 常见错误

混淆论文许可和仓库许可，或把仓库当前配置误当论文全部数据。本课引用公开入口，并记录版本。

## 16 实际模型研究

对新研究先复现纸面例子与合成任务，明确数据分组、模型版本和可观测节点。

## 17 GGUF、llama.cpp 与 AI Infra

观察点机制可对比 TransformerLens 和 llama.cpp。工作流通过配置、不可变快照与日志维持可审计性。

## 18 面试问题及参考答案

如果只给最佳 Trial 不给输入和结果表，如何甄别权衡？答：无法核对，至少保留全部目标和每个 Trial 参数。

## 19 练习

读 Evaluator 与 Optuna 的 Study API，写出它们各自应承担的参数职责。

## 20 总结

本课读源码接口和评估设计，实验采用独立玩具数据与本地代码。
