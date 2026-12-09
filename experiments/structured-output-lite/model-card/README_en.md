# Qwen4-35B-A3B-StructuredOutput-Lite-GGUF

[中文模型卡](README.md) · [Full benchmark report](benchmark_report.md) · [Hugging Face](https://huggingface.co/gong0907/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF) · [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF)

This release is a physically expert-pruned **Qwen4-35B-A3B** GGUF for structured extraction, JSON Schema generation, and native tool calling. It retains 192 of 256 routed experts per layer and keeps the original top-8 routing. The two required shards total **30.73 GB (28.62 GiB)**, **15.2%** smaller than the original UD-Q4_K_XL package. On the same RTX 4090, peak device memory was **15.96 GiB** for the pruned model and **20.32 GiB** for the baseline.

The published weights are variant **C** below. Variant E uses the same weights with grammar-constrained generation enabled per request. Use `response_format` when the application needs machine-readable output.

## Files and deployment

| File | Contents | Bytes |
| --- | --- | ---: |
| `Qwen4-35B-A3B-StructuredOutput-Lite-192E-UD-Q4_K_XL-00001-of-00002.gguf` | Main model in the original UD-Q4_K_XL mixed quantization | 19,211,460,704 |
| `Qwen4-35B-A3B-StructuredOutput-Lite-192E-UD-Q4_K_XL-00002-of-00002.gguf` | Original IQ4_NL per-layer embedding (PLE) table | 11,520,258,240 |

Place both shards in the same directory and retain their file names. Both hubs carry the same files. Verify the shards against the [SHA-256 manifest](sha256s.json).

Download from either hub.

```bash
hf download gong0907/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF \
  --include "*.gguf" --local-dir ./qwen4-lite
```

```bash
ms-hub download gongfan990/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF \
  --include "*.gguf" --local-dir ./qwen4-lite
```

The example uses the tested [llama.cpp revision](https://github.com/ggml-org/llama.cpp/commit/d2640767401fd480bd939b18209b460b57a648a4), a 2,048-token context, one slot, and CPU expert offload for six layers. Tests ran on Linux with an RTX 4090 24 GB and CUDA 12.8. Allow host memory for the workload. Peak process RSS was 29.40 GiB for C and 36.23 GiB for E with Grammar.

```bash
llama-server \
  -m ./qwen4-lite/Qwen4-35B-A3B-StructuredOutput-Lite-192E-UD-Q4_K_XL-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 \
  --ctx-size 2048 --parallel 1 --batch-size 2048 --ubatch-size 128 \
  --n-gpu-layers 99 --n-cpu-moe 6 --threads 10 --threads-batch 12 \
  --spec-type none --jinja --reasoning off
```

### Constrain output with JSON Schema

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' -d @- <<'JSON'
{
  "messages": [{"role": "user", "content": "Extract the invoice ID and total in cents. Invoice INV-2026-018 has a total of USD 128.50."}],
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
          "amount_cents": {"type": "integer"}
        },
        "required": ["invoice_id", "amount_cents"],
        "additionalProperties": false
      }
    }
  }
}
JSON
```

Read the generated object from `choices[0].message.content`. The target object in this example is `{"invoice_id":"INV-2026-018","amount_cents":12850}`. Applications should check field values against the source and handle truncation, timeouts, and parsing failures. For native tool calling, supply OpenAI-compatible `tools` and `tool_choice` and read `choices[0].message.tool_calls`. Validate the function name, arguments, and permissions before executing a tool.

## Pruning method

- The original [Qwen model](https://huggingface.co/Qwen/Qwen4-35B-A3B) was packaged by [Unsloth as UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c). This release is derived from revision `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`, architecture `qwen4exp`, using forward-only calibration and direct GGUF rewriting. The retained weights were neither retrained nor requantized.
- We ran teacher-forced inference on 128 records with the native chat template. For each layer we normalized routing mass per task and combined extraction **0.40**, tools **0.35**, JSON **0.15**, and general language **0.10**. Median expert coverage across layers was **99.2%**, and the lowest layer reached **96.9%**. The [dataset manifest](dataset_manifest.json) and [retained expert map](expert_selection_192E.json) document these inputs and selections.
- The router and routed Gate, Up, and Down weights were pruned together. The original quantized bytes were copied along the expert axis and metadata, tensor shapes, and offsets were updated. The shared expert and PLE weights were retained. The 40 main layers use calibration scores. Speculative decoding is disabled and the additional MTP layer uses a fixed expert index set. We verified 912 tensors and ran text, JSON, Chinese extraction, and tool-calling smoke tests on the RTX 4090. See the [integrity report](integrity.json) and [routing heatmap](expert_heatmap.png).

## RTX 4090 results

The six variants use the same cases, template, and deterministic grading, totaling 1,080 generation or tool requests and 96 WikiText observations. BFCL uses a 64-case subset and the official AST checker. Strict Schema scores cover 64 extraction cases and 32 Schema-generation cases. WikiText perplexity uses the same 1,024 target tokens per variant.

| ID | Configuration | Size GB | BFCL | Strict Schema | Exact extraction | WikiText PPL | Peak VRAM GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Original UD-Q4_K_XL | 36.24 | 48/64 | 0/96 | 0/64 | 7.60 | 20.32 |
| B | Mixed calibration, 192E | 30.73 | 42/64 | 0/96 | 0/64 | 8.32 | 15.96 |
| C | Task-aware calibration, 192E | 30.73 | 46/64 | 0/96 | 0/64 | 8.04 | 15.96 |
| D | A + Grammar | 36.24 | 48/64 | 92/96 | 41/64 | 7.60 | 20.32 |
| E | C + Grammar | 30.73 | 46/64 | 92/96 | 40/64 | 8.04 | 15.96 |
| F | Full UD-Q3_K_XL | 30.88 | 48/64 | 0/96 | 0/64 | 7.17 | 15.98 |

From A to C, median TTFT went from 1,300.53 to 1,029.47 ms, prefill from 462.92 to 608.43 tok/s, and decode from 99.18 to 101.48 tok/s. C scored 6.25 percentage points above B on BFCL with a paired 95% bootstrap interval of −3.12 to +15.62. F is 0.49% larger than C and scored higher on BFCL and WikiText in this evaluation. File uploads ran concurrently with F, so shared system load is a factor in its latency, throughput, and host RSS measurements.

[Full benchmark report (Chinese)](benchmark_report.md) · [Machine-readable results](benchmark.json) · [CSV](benchmark.csv) · [Quality plot](ability_comparison.png) · [Memory plot](peak_memory.png)

## Limitations

- A, B, C, and F scored 0/96 for strict Schema without Grammar. Markdown code fences around otherwise parseable JSON were common. With Grammar, E reached 92/96 for Schema, 40/64 for exact extraction, and 11/16 on the Chinese extraction subset. Schema validity and semantic correctness are evaluated separately.
- C passed 2/4 prompt-injection probes and A passed 4/4. This small diagnostic set records observed failures. Broader safety performance remains unevaluated.
- The validated scope covers text, structured output, and native tool calling. Vision, MTP, longer contexts, and performance on other hardware were outside this evaluation. Memory and latency depend on context, concurrency, offload settings, and hardware.

## License and attribution

[Apache License 2.0](LICENSE). The original model and tokenizer are from Qwen, and the source GGUF was packaged by Unsloth. This repository distributes the expert-pruned derivative weights. See the [dataset manifest](dataset_manifest.json) for evaluation and calibration sources.
