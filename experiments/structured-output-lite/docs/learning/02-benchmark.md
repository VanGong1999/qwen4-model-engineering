# 结构化能力评估与部署等价对照

JSON 语法通过只说明输出能被标准解析器接收。Schema 合规再检查类型、必填字段、允许的字段和值域。文档提取还需要比较结构中每个叶节点和来源答案的值。中文提取按 LiquidAI 标记的中文测试样本单列，包含已知和未见文档类型。

BFCL 使用固定提交中的 AST 判分代码。请求携带函数定义与用户文本，服务返回调用名称和参数。反向映射工具名称后，把内容交给官方评估器以处理可选字段及多个标准答案。并行调用比较无序集合。额外的 Hermes 多轮子集使用已有工具结果验证续接能力。

校准样本使用原生模板拼接答案，属于 teacher-forced 前向。WikiText 评估每条末段最多 64 个后续 token。对于正确 token `y_t`，交叉熵为 `L_t = logsumexp(z_t) − z_t[y_t]`。整个子集的困惑度是 `exp(ΣL/Σtokens)`。程序只读取 logits 和计算 NLL。

用于体积对照的 F 组是未剪枝低比特模型。实测 192E 模型为 30,731,718,944 字节。固定基座同一修订的 UD-Q3_K_XL 两片合计 30,881,001,760 字节，文件清单相差约 0.49%。最终报告按实际验证完成的两片逻辑大小计算 F。PLE 的 SHA-256 相等时共用现有文件。

请求逐条保存。TTFT 从发出请求测到第一个内容、思考或工具调用片段，Prefill 与 Decode 使用 llama.cpp 返回的 timing。每个服务实例记录系统 GPU 显存采样和其进程峰值 RSS。同一批基准固定上下文及卸载参数。显存包括权重、KV 缓存与计算缓冲区。进程 RSS 还包括驻留在主机内存中的 GGUF 映射页。A 到 C 实测显存从 20.32 GiB 降至 15.96 GiB，测到的 RSS 则从 23.76 GiB 升至 29.40 GiB。

```bash
python scripts/run_benchmark.py summarize outputs/benchmark-A.jsonl outputs/benchmark-B.jsonl outputs/benchmark-C.jsonl
python scripts/summarize_experiment.py
```

对相同样本的 C 与 B 组进行配对比较。Bootstrap 对样本索引重复抽样，计算平均差及其 95% 区间。模型缩小后是否更快，需要独立检查 Prefill、Decode 与 TTFT。把准确率、完整部署体积、显存和延迟放在同一对照中，是推理基础设施项目的常见取舍。

原始模型 A 与专项模型 C 在无 Grammar 时，96 条提取与 Schema 生成均未通过严格 JSON 判分。解开单层代码围栏后，两组分别有 40/64、39/64 条提取内容正确。相同模型启用 Grammar 后，D/E 的 Schema 合规率均为 92/96，提取完全正确率分别为 41/64、40/64。Grammar 在生成时约束合规的 token 路径，字段值是否来自文档仍要与参考答案逐项比较。报告同时记录严格结果和诊断统计。

复核时可从单个样本开始。用 `reports/benchmark_details.jsonl` 的 `id` 关联评估数据，核对原始输出、`finish_reason`、严格 JSON 判分和错误字段。资源测试查看 `reports/resources-C.json` 等记录，确认采样对象和 GPU 设备，再比较不同组的峰值。WikiText 的 16 条 NLL 记录应合计 1,024 个有效目标 token。环境、启动参数与逐条结果共同构成复测证据。

## 同体积低比特对照的结果

F 的实际体积比 C 大 0.49%。BFCL 子集上，F 得 48/64，C 得 46/64，C−F 的配对区间是 −12.50 至 +6.25 个百分点。围栏内容诊断中，F 有 42/64 条完全正确，C 有 39/64 条。1,024 个 WikiText 目标 token 上，F 的困惑度为 7.17，C 为 8.04。这些数据反映当前样本上的对照结果。

F 实测峰值显存为 15.98 GiB，C 为 15.96 GiB，接近相同。F 与发布文件上传并行，TTFT、吞吐和主机 RSS 会受到共用主机及文件系统的影响。完整分母、各类失败和配置放在 [A–F 基准报告](../../reports/benchmark_report.md)。
