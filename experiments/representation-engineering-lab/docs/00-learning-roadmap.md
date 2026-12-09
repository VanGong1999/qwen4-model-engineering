# 从零到一学习路线

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

沿可运行的十个实验理解残差流、向量方向、控制、权重数值与发布评估。

## 02 为什么需要这项技术

前一个 MoE 剪枝项目已有文件布局与推理经验。补上残差、观察、数学干预与独立评价的连接。

## 03 第一性原理

先固定模型与输入，再选择观察点；在已知真值上检验估计器；最后比较干预条件。

## 04 数学公式

token → embedding → 残差流 → logits → 概率 → 评估；Δ = metric(intervention) − metric(baseline)。

## 05 变量含义

metric 可以是目标 probe、KL、权重 MSE 或任务通过率，含义和分母必须注明。

## 06 手算例子

同一请求两模型分别通过与失败，记差值 −1。配对平均描述当前集合。

## 07 张量 Shape

[B,T] → [B,T,D] → [B,T,V]；投影将一个 D 维状态分解为两部分。

## 08 内存布局

保存 seed、dtype、device 与日志位置，结果 JSON 记录元数据，图表从它生成。

## 09 完整实验代码

[完整实验入口](../experiments/run.py) · [全部实验实现](../experiments/studies.py) · [单元测试](../tests/test_lab.py) · [课程 Notebook](../notebooks/representation_engineering_lab.ipynb)

## 10 代码逐段解释

先读第 1–2 节与 src/model.py；再读 3–6 节和 geometry；最后读 7–10 节对照输出，11–14 节用于源码和复盘。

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

先对齐测量单位和分母，再解释数值。CPU、CUDA 的随机模型数值和部分舍入可能不同，指标用各自的实测文件。

## 15 常见错误

将真实权重和合成实验混在同一状态，例如把随机词元输出读作模型能力。

## 16 实际模型研究

论文结论保留原实验设置。本项目的方向、权重和模式均人工合成。

## 17 GGUF、llama.cpp 与 AI Infra

旧项目仅作为 GGUF 元数据与历史评分的只读输入；结果、日志和图表写入独立路径。

## 18 面试问题及参考答案

如何连续验证三层实验？答：验证想法数值恒等式、运行时作用域、最后独立行为评价。

## 19 练习

先从可视化残差流开始，动手执行复现命令，再改一个参数和比较 JSON。

## 20 总结

十组实验由同一入口运行且逐组保存。文档、代码、图表与实际指标可互相对照。
