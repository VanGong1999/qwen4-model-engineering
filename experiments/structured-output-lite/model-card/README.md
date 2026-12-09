---
license: apache-2.0
language:
- zh
- en
pipeline_tag: text-generation
base_model: unsloth/Qwen4-35B-A3B-GGUF
tags:
- gguf
- llama-cpp
- mixture-of-experts
- structured-output
- tool-calling
---

# Qwen4-35B-A3B-StructuredOutput-Lite-GGUF

[English model card](README_en.md) · [完整评测](benchmark_report.md) · [Hugging Face](https://huggingface.co/gong0907/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF)

这是基于 **Qwen4-35B-A3B** 的 GGUF MoE 物理剪枝版本，面向结构化信息抽取、JSON Schema 生成与原生工具调用。每层路由专家由 256 减至 192，主干仍采用 Top-8 路由。两片合计 **30.73 GB（28.62 GiB）**，比原始 UD-Q4_K_XL 小 **15.2%**。在同一台 RTX 4090 上，专项版的峰值显存为 **15.96 GiB**，基座为 **20.32 GiB**。

该版本实际上传的是评测中的 **C 组**。E 组使用完全相同的权重，在请求中启用 Grammar 约束。需要可直接解析的 JSON 时，请使用下文的 `response_format` 方式。

## 权重与部署

| 文件 | 内容 | 字节 |
| --- | --- | ---: |
| `Qwen4-35B-A3B-StructuredOutput-Lite-192E-UD-Q4_K_XL-00001-of-00002.gguf` | 主干，保留原始 UD-Q4_K_XL 混合量化编码 | 19,211,460,704 |
| `Qwen4-35B-A3B-StructuredOutput-Lite-192E-UD-Q4_K_XL-00002-of-00002.gguf` | 基座的 PLE 词嵌入表，原始 IQ4_NL | 11,520,258,240 |

运行时需要两片文件放在同一目录，并保留文件名。模型卡、评测和权重在两个平台上使用同一版本。下载后可按 [SHA-256 清单](sha256s.json) 校验。

从其中一个平台下载。

```bash
hf download gong0907/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF \
  --include "*.gguf" --local-dir ./qwen4-lite
```

```bash
ms-hub download gongfan990/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF \
  --include "*.gguf" --local-dir ./qwen4-lite
```

以下命令使用实测的 [llama.cpp 提交](https://github.com/ggml-org/llama.cpp/commit/d2640767401fd480bd939b18209b460b57a648a4)、2048 上下文、单并发及六层 CPU 专家卸载。运行环境为 Linux、RTX 4090 24 GB、CUDA 12.8。主机内存应按工作负载预留。C 组主机进程峰值 RSS 为 29.40 GiB，使用 Grammar 的 E 组实测为 36.23 GiB。

```bash
llama-server \
  -m ./qwen4-lite/Qwen4-35B-A3B-StructuredOutput-Lite-192E-UD-Q4_K_XL-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 2048 --parallel 1 --batch-size 2048 --ubatch-size 128 \
  --n-gpu-layers 99 --n-cpu-moe 6 --threads 10 --threads-batch 12 \
  --spec-type none --jinja --reasoning off
```

### 用 JSON Schema 约束输出

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -d @- <<'JSON'
{
  "messages": [{"role": "user", "content": "从下面的文档提取发票号与应付金额（以分为单位）。文档：发票 INV-2026-018，应付人民币 128.50 元。"}],
  "temperature": 0,
  "max_tokens": 128,
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "invoice",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "invoice_id": {"type": "string"},
          "amount_fen": {"type": "integer"}
        },
        "required": ["invoice_id", "amount_fen"],
        "additionalProperties": false
      }
    }
  }
}
JSON
```

在 `choices[0].message.content` 读取结果。该请求的目标对象为 `{"invoice_id":"INV-2026-018","amount_fen":12850}`。应用端应核对字段值与原文，并处理截断、超时和解析错误。对于原生工具调用，在请求中传入 OpenAI 兼容的 `tools` 和 `tool_choice`，从 `choices[0].message.tool_calls` 读取调用。执行任何工具前，由应用验证函数名、参数和权限。

## 剪枝方法

- 基础权重来自 [Qwen 官方模型](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的 [Unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c)，固定修订 `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`，架构为 `qwen4exp`。本版本只做前向校准和 GGUF 重写，无训练、反向传播或再次量化。
- 用原生 chat template 对 128 条带参考答案的记录做 teacher-forced 前向。每层按任务域累计专家归一化路由权重，再按提取 **0.40**、工具调用 **0.35**、JSON **0.15**、通用语言 **0.10** 混合。128 条的逐层专家覆盖率中位数为 **99.2%**，最低为 **96.9%**。公开 [数据清单](dataset_manifest.json) 和 [逐层专家索引](expert_selection_192E.json)。
- 同步裁剪 Router 以及 routed Gate、Up、Down。保留专家沿 GGUF 的专家轴按原始量化字节复制，更新元数据、形状与偏移。保留 Shared Expert 和 PLE。40 个主干层使用校准评分，关闭推测解码且对额外 MTP 层使用固定专家索引。发布包通过 912 项张量校验和 RTX 4090 上的文本、JSON、中文提取及工具调用烟测。见 [完整性记录](integrity.json) 和 [路由热力图](expert_heatmap.png)。

## RTX 4090 实测

六组使用同一套样本、模板与确定性评估，共 1,080 条生成或工具调用请求和 96 条 WikiText 记录。BFCL 为 64 条官方 AST 子集。严格 Schema 指标覆盖 64 条提取和 32 条 Schema 生成。WikiText 的困惑度按每组相同的 1,024 个目标 token 计算。

| 组别 | 配置 | 部署 GB | BFCL | 严格 Schema | 提取完全正确 | WikiText PPL | 峰值显存 GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 原始 UD-Q4_K_XL | 36.24 | 48/64 | 0/96 | 0/64 | 7.60 | 20.32 |
| B | 混合校准 192E | 30.73 | 42/64 | 0/96 | 0/64 | 8.32 | 15.96 |
| C | 专项校准 192E | 30.73 | 46/64 | 0/96 | 0/64 | 8.04 | 15.96 |
| D | A + Grammar | 36.24 | 48/64 | 92/96 | 41/64 | 7.60 | 20.32 |
| E | C + Grammar | 30.73 | 46/64 | 92/96 | 40/64 | 8.04 | 15.96 |
| F | 完整 UD-Q3_K_XL | 30.88 | 48/64 | 0/96 | 0/64 | 7.17 | 15.98 |

C 相对 A 的 TTFT 中位数由 1,300.53 ms 降至 1,029.47 ms，Prefill 从 462.92 升至 608.43 tok/s，Decode 从 99.18 升至 101.48 tok/s。C 与 B 的 BFCL 差为 +6.25 个百分点，配对 95% bootstrap 区间为 −3.12 至 +15.62。F 只比 C 大 0.49%，在本批 BFCL 与 WikiText 上得分更好。F 的评估与文件上传并行，比较其延迟、吞吐和主机 RSS 时应考虑共享负载。

[逐项评测](benchmark_report.md) · [机器可读结果](benchmark.json) · [CSV](benchmark.csv) · [能力对比图](ability_comparison.png) · [内存对比图](peak_memory.png)

## 已知限制

- 无 Grammar 的 A、B、C、F 在这组 96 条请求上的严格 Schema 均为 0/96，常见失败是用 Markdown 围栏包装 JSON。启用 Grammar 后，E 为 92/96，字段完全正确为 40/64，中文子集为 11/16。Schema 合规与语义正确分别评估。
- C 在四条提示注入探针上通过 2/4，A 为 4/4。该子集用于暴露已观察到的失败，通用安全表现仍待评估。
- 本发布的验证范围为文本、结构化输出和原生工具调用。视觉、MTP、较长上下文及其他设备的性能没有纳入这轮验证。显存和延迟取决于上下文、并发、CPU 卸载及硬件。

## 许可证与归属

[Apache License 2.0](LICENSE)。感谢 Qwen 团队提供原始模型和 tokenizer，以及 Unsloth 提供原始 GGUF。本仓库发布的是在该 GGUF 上进行专家剪枝后的衍生权重。评测引用和数据来源见 [数据清单](dataset_manifest.json)。
