# 进一步学习与扩展练习

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

在 CPU 上完成从单方向到子空间、统计验证与源码比较的学习计划。

## 02 为什么需要这项技术

先复用受控合成实验跨过理论与工程的鸿沟，再阅读复杂模型行为。

## 03 第一性原理

可改变一个变量并预先给出预测的实验优于扩大模型规模。多 seed、留出与负对照有助于评估稳健性。

## 04 数学公式

多轴正交补为 P=I−QQᵀ，条件 QᵀQ=I；方向角通过 arccos(cosine) 恢复。

## 05 变量含义

Q 的列是一组正交单位方向，D×k，P 为 D×D。不同 seed 给出估计分布，而不是只给一个点。

## 06 手算例子

在三维取 Q=[e₁,e₂]，P 把 (2,3,4) 变为 (0,0,4)。改用不正交的两列时 QR 正交化后再计算。

## 07 张量 Shape

Q [D,k]，x [D]，Qᵀx [k]；无需构造 D² 矩阵即可计算 x−Q(Qᵀx)。

## 08 内存布局

缓存 Q 与固定随机状态，不保存所有高维输入；用机制测试验证 hook 与量化布局。

## 09 完整实验代码

[完整实验入口](../experiments/run.py) · [全部实验实现](../experiments/studies.py) · [单元测试](../tests/test_lab.py) · [课程 Notebook](../notebooks/representation_engineering_lab.ipynb)

## 10 代码逐段解释

先扩 03 的数据生成器，再扩 04 投影，使用原试验和独立留出检查，再加一项单元测试。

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

![方向估计当前基准](../outputs/figures/03-direction-error.png)

## 14 结果分析

原结果提供基线。新增实验要区分重复验证和扩展假设，不用同一数据决定预期。

## 15 常见错误

一次同时更换 dtype、维数和噪声会失去控制。探索之后需要新的固定评估。

## 16 实际模型研究

推荐顺序：读 [RepE](https://arxiv.org/abs/2310.01405) 的定义，读 [CAA](https://arxiv.org/abs/2312.06681) 的指标，再读 [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 的 HookCache。

## 17 GGUF、llama.cpp 与 AI Infra

外接 SSD 保存源码、JSON、图与 Markdown；本地设备可持续运行。部署比较扩展到带预算的多目标。

## 18 面试问题及参考答案

为何需要负对照？答：等幅无关方向可区分整体尺度效应和目标方向的特异性。

## 19 练习

三步练习：加入无关方向负对照；用 QR 处理双轴；改量化块尺寸并解释方向误差。

## 20 总结

把扩展落实成可复现的小实验，记录假设、证据、边界和复盘。
