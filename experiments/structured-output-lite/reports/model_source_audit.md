# 模型下载来源

2026-12-09 检查了四个候选仓库。

| 仓库 | HF revision | 用途 |
| --- | --- | --- |
| `Qwen/Qwen4-35B-A3B` | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | 官方配置、许可证与 tokenizer 参考 |
| `unsloth/Qwen4-35B-A3B-GGUF` | `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c` | UD-Q4_K_XL、同发布者低比特对照 |
| `anik-jha/Qwen4-35B-A3B-16GB-GGUF` | `e17dbb20c889e6aa4df3657d8b8248605d5d0a30` | 已剪枝的 REAP50 参考 |
| `ggml-org/Qwen4-35B-A3B-GGUF` | `a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11` | llama.cpp 的权重发布与兼容性参考 |

[Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Anik Jha](https://huggingface.co/anik-jha/Qwen4-35B-A3B-16GB-GGUF) · [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)

基座的两片文件由 ModelScope 提供。两片大小及 SHA-256 都与固定 Hugging Face 修订的公开文件清单相符。固定 ModelScope 提交按文件选择，因为文件更新历史不同。远端只下载这一套初始量化。单独的视觉和额外 MTP 文件从清单中排除。

| 路径 | 字节 | SHA-256 | ModelScope 文件 revision |
| --- | ---: | --- | --- |
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` | `665334bb323f5d8132b7589111c5e794695a14a1` |
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` | `0cf55b45d14d0748b18b60b317acef3f8acf6091` |

总计 36,239,364,384 字节，约 33.75 GiB。第二片由单个 PLE 词嵌入张量构成。固定的 UD-Q3_K_XL 文件清单显示总部署大小为 30,881,001,760 字节，其中 PLE 分片的 SHA-256 与基座完全相同。待 192E 输出后按完整部署字节选择最接近的更低比特候选。

[ModelScope 权重仓库](https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF) · [Hugging Face 文件树](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-Q4_K_XL)

官方 tokenizer 使用 tiktoken BPE，配置词表大小 248,320。路由校准采用 GGUF 内嵌模板。用于审计的官方兼容 tokenizer JSON、tiktoken 词表、Jinja 模板及 Apache-2.0 文件均已按 ModelScope 文件提交下载并通过 SHA-256。配置报告记录用到的模型文件版本和磁盘预留。全量文件校验由下载任务保存。

[官方 ModelScope 配置](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)
