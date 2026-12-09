# Qwen4 模型工程实战

从两次在 RTX 4090 上完成的实验出发，理解模型的权重如何缩小、推理结果怎样评估，以及怎样观察 Transformer 的内部计算。

**[打开 GitHub Pages 互动站](https://vangong1999.github.io/qwen4-model-engineering/)** · [实验流程](https://vangong1999.github.io/qwen4-model-engineering/#path) · [实测对照](https://vangong1999.github.io/qwen4-model-engineering/#results) · [数据台](https://vangong1999.github.io/qwen4-model-engineering/#archive) · [文档库](https://vangong1999.github.io/qwen4-model-engineering/#library)

| 项目 | 做了什么 | 主要证据 |
| --- | --- | --- |
| [Qwen4 专家剪枝与 GGUF 部署](experiments/structured-output-lite/) | 用 128 条任务混合样本观测路由，按原量化字节物理裁剪 256E → 192E，在 RTX 4090 上做加载、完整性和 A–F 基准。 | [Benchmark](experiments/structured-output-lite/reports/benchmark_report.md) · [张量清单](experiments/structured-output-lite/reports/tensor_inventory.csv) · [专家路由图](experiments/structured-output-lite/reports/expert_heatmap.png) |
| [表征工程实验室](experiments/representation-engineering-lab/) | 用随机 Tiny Transformer 和合成数据做 Hook、方向估计、干预、KL、多目标优化和量化误差十项实验，在 Mac CPU 和 CUDA 上验证。 | [14 模块交互实验室](https://vangong1999.github.io/qwen4-model-engineering/lab/) · [中文路线](experiments/representation-engineering-lab/docs/00-learning-roadmap.md) · [41 页 PDF](experiments/representation-engineering-lab/docs/representation-engineering-lab.pdf) |

## 白话流程

~~~mermaid
flowchart LR
    A["确认 GGUF 布局"] --> B["用校准样本观察路由"]
    B --> C["按任务选择保留专家"]
    C --> D["裁剪原量化块并核对哈希"]
    D --> E["同硬件比较 A–F"]
    F["搭建随机小 Transformer"] --> G["用 Hook 捕捉中间张量"]
    G --> H["估方向并施加无害干预"]
    H --> I["量化概率漂移与副作用"]
    I --> J["留出验证与文档复现"]
~~~

第一条路线处理真实的 Qwen4 权重。第二条路线用随机小模型隔离原理，合成方向结果只适用于教学实验。

## 两条关键结果

- 专项 192E 完整 GGUF 从 **36.24 GB** 减至 **30.73 GB**，4090 峰值显存从 **20.32 GiB** 减至 **15.96 GiB**。同一专项权重加 Grammar 后，严格 Schema 合规为 **92/96**，提取完全正确为 **40/64**。
- 低比特完整对照 F 仅比专项 192E 大 **0.49%**，本批 BFCL 得分 **48/64 对 46/64**、WikiText 困惑度 **7.17 对 8.04**。普通 192E 的 BFCL 为 **42/64**，专项相对普通的配对区间跨零。见 [完整结果与局限](experiments/structured-output-lite/reports/benchmark_report.md)。

## 模型与复现

发布权重为专项 192E，两片合计 **30.73 GB**，可以从 [Hugging Face](https://huggingface.co/gong0907/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF) 或 [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF) 下载。[SHA-256](experiments/structured-output-lite/model-card/sha256s.json) · [中文模型卡](experiments/structured-output-lite/model-card/README.md)

- 剪枝所需的固定上游提交、数据下载命令和校验步骤见 [剪枝项目 README](experiments/structured-output-lite/README.md)。
- 表征实验使用已有 Python、PyTorch、NumPy、Matplotlib 和 pytest，切换 CPU 与 CUDA 的方式见 [表征项目 README](experiments/representation-engineering-lab/README.md)。
- 静态站可用 Python 标准库从实测产物重建。执行 python3 tools/build_site.py，再执行 python3 -m http.server 8765 --directory docs。Pages 发布源是 main 分支的 /docs。
- 公开归档保留所有 1,080 条评测记录的 ID、分数、状态及计时；第三方原文由数据下载脚本按固定版本取得。原模型权重、数据缓存、机器环境和 SDK 上传缓存留在相应上游或本地归档。[公开文件说明](PUBLICATION.md)
