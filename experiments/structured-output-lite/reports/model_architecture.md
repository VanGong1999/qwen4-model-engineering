# 模型结构

| 项目 | 官方配置与基座 GGUF 头 |
| --- | --- |
| 模型家族 | Qwen4-35B-A3B |
| Transformers 文本架构 | `qwen4_moe_text` |
| GGUF 架构 | `qwen4exp` |
| 主干层 | 40 |
| Attention | 30 层 Gated DeltaNet，10 层 Qwen Sparse Attention |
| Hidden size | 2048 |
| 路由专家 | 每层 256，激活 8 |
| Shared expert | 每层 1，专家宽度 512 |
| 路由专家隐藏宽度 | 512 |
| MTP | 一层，随 UD-Q4_K_XL 第一片内嵌 |
| PLE | 一张独立分片的 3-gram embedding 表 |
| 上下文上限 | 配置为 1,048,576，首轮实验上下文设为 2048 |
| GGUF 头 | 第一片 911 个张量，第二片 1 个张量，32 字节对齐 |

Qwen 公布主模型约 35B 参数，另有约 20B 的 n-gram embedding 和约 2B 的 MTP。Hugging Face 发布文章给出主干约 3.8B 活跃参数。精确 GGUF 元素数以文件的张量清单合计为准。MTP 对量化文件的影响包括第 41 个专家层及 `nextn.*` 投影。

[官方配置](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json) · [Hugging Face 发布文章](https://huggingface.co/blog/qwen4)

## 专家张量

| 角色 | GGML 维度 | 基座类型 |
| --- | --- | --- |
| `ffn_gate_inp.weight` | `[2048, 256]` | F32 |
| `ffn_gate_exps.weight` | `[2048, 512, 256]` | Q4_K 或 Q5_K |
| `ffn_up_exps.weight` | `[2048, 512, 256]` | Q4_K 或 Q5_K |
| `ffn_down_exps.weight` | `[512, 2048, 256]` | Q5_K 或 Q6_K |
| `ffn_gate_inp_shexp.weight` | `[2048]` | F32 |

GGUF 将专家存储在最外层维度。NumPy 的 mmap 视图把该维度放在 axis 0。每个保留索引对应完整的量化行和原始块字节，Router、Gate、Up、Down 使用相同的新索引映射。源文件中的 PLE 和 Shared Expert 字节完整保留。第 41 层的专家物理宽度跟随全局元数据，选取固定的索引前缀，其评分字段保留为 null。发布候选仅使用主干推理。

[固定 llama.cpp 的 Qwen4 实现](https://github.com/ggml-org/llama.cpp/blob/d2640767401fd480bd939b18209b460b57a648a4/src/models/qwen4exp.cpp)

## 固定量化文件头的精确元素数

| 区域 | 张量元素数 |
| --- | ---: |
| 主干第一至第 40 层及共用常规张量 | 35,037,607,040 |
| 文件中内嵌的 `blk.40` MTP 块 | 858,624,768 |
| `per_layer_token_embd.weight` | 20,480,458,752 |
| 两片合计 | 56,376,690,560 |

第二片的唯一张量形状为 `[128,160003584]`，量化为 IQ4_NL，payload 为 11,520,258,048 字节。精确数字取自固定 Unsloth GGUF 的张量维度，涵盖该量化发布所携带的 MTP 块。厂商对 MTP 模块的公布参数口径以其发布说明为准。
