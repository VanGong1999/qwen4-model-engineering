# AI Infra 面试题与参考答案

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

把数学性质、推理机制和工程验证讲成可操作的面试解答。

## 02 为什么需要这项技术

面试常要求从 Shape、内存、数值误差一路解释行为，而非背概念。

## 03 第一性原理

先说具体张量与分母，再说明可执行的验证步骤，最后界定结果适用范围。

## 04 数学公式

R′=R+f(LN(R))；x⊥=x−(x·û)û；KL=H(P,Q)−H(P)。

## 05 变量含义

R 为 residual，f 为支路，x、û 在同一坐标空间，P/Q 为同词表分布。

## 06 手算例子

D=64 的 [2,12,D] float32 数据占 6,144 bytes。抓单 token 数据为 512 bytes，但 view 可能引用完整 storage。

## 07 张量 Shape

[B,T,D] 与 [B,T,V] 的最后一维含义不同，权重 [out,in] 与批量 GEMM 使用转置。

## 08 内存布局

区分逻辑元素字节、storage 和 allocator 预留；只报告实际测量口径。

## 09 完整实验代码

[完整实验入口](../experiments/run.py) · [全部实验实现](../experiments/studies.py) · [单元测试](../tests/test_lab.py) · [课程 Notebook](../notebooks/representation_engineering_lab.ipynb)

## 10 代码逐段解释

以测试中因果前缀、Hook 回退、投影矩阵、KL 与权限检查为可执行佐证。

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

跨设备的数值差异可用 dtype、随机初始化、后端及统计口径解释。

## 15 常见错误

口述没有容差或 Shape。把 readout probe 误当作行为真值，或混淆训练和推理的状态。

## 16 实际模型研究

先解释玩具观测如何推向设计良好的真实研究，再交代不可直接外推的边界。

## 17 GGUF、llama.cpp 与 AI Infra

把 Hook 通信成本、GGUF weight layout、离线评测分母与发布风险放进同一解释。

## 18 面试问题及参考答案

| 常见问题 | 参考答案 |
| --- | --- |
| 如何区分 attention 与 residual 更新？ | attention 返回 [B,T,D] 增量，resid_mid 是原状态和增量之和。 |
| 为什么 Q/K 带 head 维？ | 各头用独立子空间计算相似度，拼接恢复 D。 |
| Causal mask 如何验？ | 同一前缀分别单跑与在更长序列中跑，前缀输出应相等。 |
| detach 和 clone 区别？ | detach 去掉梯度关系而可共享 storage，clone 分配新存储。 |
| CPU 快照何时影响性能？ | 设备拷贝和同步可能串行化原本可以并行的工作。 |
| 如何避免 Hook 叠加？ | 用带异常清理的上下文，退出 remove，再跑无干预基准对照。 |
| DoM 为什么受噪声影响？ | 均值差噪声的每维方差约为 2σ²/n，高维误差会积累。 |
| PCA 首轴是否就是目标行为？ | 它解释最大方差，标签和行为可能与该方向不同。 |
| 如何在 O(D) 内算正交分量？ | 单位化方向后做一次点积与缩放相减。 |
| 左乘投影而 rank 仍相同可能吗？ | 可能，原像可落在投影保留的子空间，或仍保有相同维数。 |
| 为什么 KL 非对称？ | 两个顺序下的期望来自不同分布。 |
| 如何解释投影后的 Pareto 图？ | 二维隐藏了第三目标的非支配关系。 |
| GGUF 为什么一般不能直接做矩阵运算？ | 打包整数与块尺度共享，矩阵乘法会改变数值关系与编码。 |
| 历史 4/4 与 2/4 能说明什么？ | 说明该成对子集的观测差异，整体能力需要更多独立样本。 |
| 模型建议调用工具，授权在哪里做？ | 服务侧 broker 根据工具名、参数、权限与确认状态决定执行。 |

## 19 练习

任选三题画出数据流图，再用 pytest 的测试名解释如何验证你的推断。

## 20 总结

完整回答要包含输入、输出、正确性条件、实验和失效模式。
