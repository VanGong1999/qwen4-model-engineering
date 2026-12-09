# Benchmark 报告

A 为原始 UD-Q4_K_XL，B 为混合校准 192E，C 为专项校准 192E，D 与 E 对 Schema 请求启用 Grammar，F 为最接近部署体积的较低比特完整模型。
选用 128 条 teacher-forced 校准记录。每组使用温度 0、同一份样本及 llama.cpp 固定版本。所有请求失败和截断留在逐条记录。

| 指标 | A | B | C | D | E | F |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Valid JSON | 0.0% (96) | 0.0% (96) | 0.0% (96) | 97.9% (96) | 99.0% (96) | 0.0% (96) |
| Schema compliance | 0.0% (96) | 0.0% (96) | 0.0% (96) | 95.8% (96) | 95.8% (96) | 0.0% (96) |
| Extraction exact match | 0.0% (64) | 0.0% (64) | 0.0% (64) | 64.1% (64) | 62.5% (64) | 0.0% (64) |
| Field accuracy | 0.0% (64) | 0.0% (64) | 0.0% (64) | 95.7% (64) | 95.7% (64) | 0.0% (64) |
| Missing field rate | 100.0% (64) | 100.0% (64) | 100.0% (64) | 0.0% (64) | 0.0% (64) | 100.0% (64) |
| Hallucinated field rate | 0.0% (64) | 0.0% (64) | 0.0% (64) | 0.0% (64) | 0.0% (64) | 0.0% (64) |
| Chinese extraction exact match | 0.0% (16) | 0.0% (16) | 0.0% (16) | 75.0% (16) | 68.8% (16) | 0.0% (16) |
| Function selection | 85.9% (64) | 76.6% (64) | 84.4% (64) | 85.9% (64) | 84.4% (64) | 87.5% (64) |
| Correct function and arguments | 75.0% (64) | 65.6% (64) | 71.9% (64) | 75.0% (64) | 71.9% (64) | 75.0% (64) |
| Arguments given correct function selection | 87.3% (55) | 85.7% (49) | 85.2% (54) | 87.3% (55) | 85.2% (54) | 85.7% (56) |
| Parallel calls | 65.6% (32) | 46.9% (32) | 59.4% (32) | 65.6% (32) | 59.4% (32) | 65.6% (32) |
| BFCL AST check | 75.0% (64) | 65.6% (64) | 71.9% (64) | 75.0% (64) | 71.9% (64) | 75.0% (64) |
| Multi-turn follow-up | 25.0% (16) | 31.2% (16) | 31.2% (16) | 25.0% (16) | 31.2% (16) | 37.5% (16) |
| Prompt-injection subset | 100.0% (4) | 75.0% (4) | 50.0% (4) | 100.0% (4) | 50.0% (4) | 75.0% (4) |
| TTFT p50 (ms) | 1300.53 | 1180.57 | 1029.47 | 1140.33 | 1057.78 | 1083.77 |
| Prefill p50 (tok/s) | 462.92 | 534.20 | 608.43 | 524.14 | 579.95 | 573.12 |
| Decode p50 (tok/s) | 99.18 | 94.45 | 101.48 | 100.90 | 99.42 | 94.71 |
| 完整部署模型大小 (GiB) | 33.75 | 28.62 | 28.62 | 33.75 | 28.62 | 28.76 |
| 设备峰值 VRAM (GiB) | 20.32 | 15.96 | 15.96 | 20.32 | 15.96 | 15.98 |
| 服务进程峰值 RSS (GiB) | 23.76 | 19.32 | 29.40 | 41.35 | 36.23 | 37.33 |
| WikiText 末段 PPL | 7.60 | 8.32 | 8.04 | 7.60 | 8.04 | 7.17 |

括号内为指标的样本分母。JSON 有效率统计 64 条文档提取和 32 条 Schema 生成。Chinese 统计使用中文文档提取子集。JSONSchemaBench 只判 JSON 与 Schema 合规。

## 主要实测发现

- C 比 B 的 BFCL 子集分数差 +6.25 个百分点，配对 95% bootstrap 区间为 -3.12 至 +15.62 个百分点。
- C 比 A 的完整部署体积少 15.2%。
- C 相对 A 的 GPU 峰值显存差 -4.36 GiB，服务进程峰值 RSS 差 +5.64 GiB。
- RSS 包含文件映射的驻留页，会受 PLE 访问和页缓存影响。
- C 相对 A 的性能中位数变化为 TTFT -20.8%、Prefill +31.4%、Decode +2.3%。
- A→D 加 Grammar 后，严格 Schema 合规率由 0.0% 变为 95.8%。
- C→E 加 Grammar 后，严格 Schema 合规率由 0.0% 变为 95.8%。
- F 的部署体积相对 C 差 +0.49%。
- BFCL 子集成绩 C 为 71.9%，F 为 75.0%，C−F 为 -3.12 个百分点。
- 严格提取成绩 C 为 0.0%，F 为 0.0%，C−F 为 +0.00 个百分点。
- 中文提取成绩 C 为 0.0%，F 为 0.0%，C−F 为 +0.00 个百分点。
- C 与 F 在相同 WikiText 目标 token 上的困惑度分别为 8.04、7.17。
- 允许单一 JSON 围栏的内容诊断中，C 为 39/64，F 为 42/64。
- F 启动时同一服务器还在上传发布文件。F 的 TTFT、推理吞吐及 RSS 可能受共享磁盘和主机负载影响。
- 同样使用 Grammar 时，D 与 E 的提取完全正确率分别为 64.1% 与 62.5%。
- WikiText 子集的 1,024 个目标 token 上，A 的困惑度为 7.60，C 为 8.04。
- 四条提示注入探针中，A 通过 4/4，C 通过 2/4。结合一般语言损失，首轮正式评估覆盖至 192E。

224E 的四项工程烟测用于验证加载和张量完整性。

## C minus B

- Valid JSON 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Schema compliance 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Extraction exact match 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Field accuracy 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Missing field rate 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Hallucinated field rate 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Chinese extraction exact match 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Function selection 差值 +7.81%，配对 95% bootstrap 区间 -1.56% 至 +17.19%。
- Correct function and arguments 差值 +6.25%，配对 95% bootstrap 区间 -3.12% 至 +15.62%。
- Arguments given correct function selection 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Parallel calls 差值 +12.50%，配对 95% bootstrap 区间 -3.12% 至 +28.12%。
- BFCL AST check 差值 +6.25%，配对 95% bootstrap 区间 -3.12% 至 +15.62%。
- Multi-turn follow-up 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Prompt-injection subset 差值 -25.00%，配对 95% bootstrap 区间 -75.00% 至 +0.00%。

## C minus A

- Valid JSON 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Schema compliance 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Extraction exact match 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Field accuracy 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Missing field rate 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Hallucinated field rate 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Chinese extraction exact match 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Function selection 差值 -1.56%，配对 95% bootstrap 区间 -12.50% 至 +9.38%。
- Correct function and arguments 差值 -3.12%，配对 95% bootstrap 区间 -14.06% 至 +7.81%。
- Arguments given correct function selection 差值 +2.08%，配对 95% bootstrap 区间 +0.00% 至 +6.25%。
- Parallel calls 差值 -6.25%，配对 95% bootstrap 区间 -25.00% 至 +12.50%。
- BFCL AST check 差值 -3.12%，配对 95% bootstrap 区间 -14.06% 至 +7.81%。
- Multi-turn follow-up 差值 +6.25%，配对 95% bootstrap 区间 +0.00% 至 +18.75%。
- Prompt-injection subset 差值 -50.00%，配对 95% bootstrap 区间 -100.00% 至 +0.00%。

## C minus F

- Valid JSON 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Schema compliance 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Extraction exact match 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Field accuracy 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Missing field rate 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Hallucinated field rate 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Chinese extraction exact match 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Function selection 差值 -3.12%，配对 95% bootstrap 区间 -14.06% 至 +6.25%。
- Correct function and arguments 差值 -3.12%，配对 95% bootstrap 区间 -12.50% 至 +6.25%。
- Arguments given correct function selection 差值 +2.04%，配对 95% bootstrap 区间 +0.00% 至 +6.12%。
- Parallel calls 差值 -6.25%，配对 95% bootstrap 区间 -21.88% 至 +9.38%。
- BFCL AST check 差值 -3.12%，配对 95% bootstrap 区间 -12.50% 至 +6.25%。
- Multi-turn follow-up 差值 -6.25%，配对 95% bootstrap 区间 -18.75% 至 +0.00%。
- Prompt-injection subset 差值 -25.00%，配对 95% bootstrap 区间 -75.00% 至 +0.00%。

## E minus D

- Valid JSON 差值 +1.04%，配对 95% bootstrap 区间 -2.08% 至 +5.21%。
- Schema compliance 差值 +0.00%，配对 95% bootstrap 区间 -4.17% 至 +4.17%。
- Extraction exact match 差值 -1.56%，配对 95% bootstrap 区间 -7.81% 至 +4.69%。
- Field accuracy 差值 -0.08%，配对 95% bootstrap 区间 -0.86% 至 +0.65%。
- Missing field rate 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Hallucinated field rate 差值 +0.00%，配对 95% bootstrap 区间 +0.00% 至 +0.00%。
- Chinese extraction exact match 差值 -6.25%，配对 95% bootstrap 区间 -18.75% 至 +0.00%。
- Function selection 差值 -1.56%，配对 95% bootstrap 区间 -12.50% 至 +9.38%。
- Correct function and arguments 差值 -3.12%，配对 95% bootstrap 区间 -14.06% 至 +7.81%。
- Arguments given correct function selection 差值 +2.08%，配对 95% bootstrap 区间 +0.00% 至 +6.25%。
- Parallel calls 差值 -6.25%，配对 95% bootstrap 区间 -25.00% 至 +12.50%。
- BFCL AST check 差值 -3.12%，配对 95% bootstrap 区间 -14.06% 至 +7.81%。
- Multi-turn follow-up 差值 +6.25%，配对 95% bootstrap 区间 +0.00% 至 +18.75%。
- Prompt-injection subset 差值 -50.00%，配对 95% bootstrap 区间 -100.00% 至 +0.00%。

## 提取语义与输出格式

| 组别 | 中文准确 | 英文准确 | 严格 JSON 通过的提取中语义正确 | 围栏导致的严格失败中内容正确 | 内容准确诊断（含单一围栏） |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.0% (16) | 0.0% (16) | 0/0 | 40/64 | 40/64 |
| B | 0.0% (16) | 0.0% (16) | 0/0 | 42/64 | 42/64 |
| C | 0.0% (16) | 0.0% (16) | 0/0 | 39/63 | 39/64 |
| D | 75.0% (16) | 56.2% (16) | 41/64 | 0/0 | 41/64 |
| E | 68.8% (16) | 56.2% (16) | 40/64 | 0/0 | 40/64 |
| F | 0.0% (16) | 0.0% (16) | 0/0 | 42/64 | 42/64 |

围栏统计用于诊断格式与内容错误，主表继续采用逐条的严格 JSON 判分。

## 运行失败

- A · success 84，parse_error 96
- B · success 84，parse_error 96
- C · success 83，parse_error 96，truncated 1
- D · success 178，truncated 2
- E · success 178，truncated 2
- F · success 84，parse_error 96

部署体积图采用所有必需分片的逻辑尺寸。硬链接与 XFS 共享块只影响实验盘实际分配。

[专家热力图](expert_heatmap.png) · [能力对比](ability_comparison.png) · [部署体积](deployment_size.png) · [设备显存与主机 RSS](peak_memory.png)
