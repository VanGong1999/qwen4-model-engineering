# 上游源码

| 仓库 | 固定提交 | 许可证 | 复用位置 |
| --- | --- | --- | --- |
| anik-jha/moep | `400603b404b517172d1c85e1dc0cfd97f9977e1c` | MIT | 专家张量命名与 native graph callback 设计 |
| CerebrasResearch/reap | `1970473c51ca3caeb98c10392f15b3a08a672974` | Apache-2.0 | REAP 公式和观察器参考 |
| ggml-org/llama.cpp | `d2640767401fd480bd939b18209b460b57a648a4` | MIT | Qwen4 CUDA/CPU 推理、GGUF、chat template |
| guidance-ai/jsonschemabench | `9a94995b9279ae3af3aed4b2629172790b968d14` | 数据集 MIT，检出的代码仓库缺少根许可证文件 | Schema 基准研究 |
| ShishirPatil/gorilla | `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8` | Apache-2.0 | BFCL v4 数据和原版 AST 判分 |
| vllm-project/llm-compressor | `82433246180484d424a4d39e9d5bcb265b47f088` | Apache-2.0 | REAP 和结构化专家剪枝实现比较 |

`moep/src/moep/gguf_prune.py` 直接裁剪 GGUF 量化行。该提交的入口读取单个文件并重写 split 元数据。本项目复用其专家张量规则，扩展对整套分片、固定宽度和未改动 PLE 分片的验证。

`moep/native/moe_stats/moe_stats.cpp` 通过 llama.cpp callback 累计计数、门控权重和输出范数。项目中的 C++ 工具按任务、token 阶段和 split-half 聚合，验证每个主干层都收到了所有 token 的路由事件。llama.cpp CUDA 构建已在服务器完成，启用 SM 8.9。混合 GPU 和 CPU 卸载使用同一固定源码。

Cerebras REAP 和 llm-compressor 都可参考其 saliency 实现。实验仅运行量化 GGUF 的前向计算。BFCL 使用原版 AST 评分函数和完整的原始函数定义。本地只为模型命名配置提供一个映射，避免导入官方包的在线厂商客户端。工具名在模型输出之后映射回 BFCL 官方名称。

[moep](https://github.com/anik-jha/moep) · [REAP](https://github.com/CerebrasResearch/reap) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [JSONSchemaBench](https://github.com/guidance-ai/jsonschemabench) · [BFCL](https://github.com/ShishirPatil/gorilla) · [llm-compressor](https://github.com/vllm-project/llm-compressor)
