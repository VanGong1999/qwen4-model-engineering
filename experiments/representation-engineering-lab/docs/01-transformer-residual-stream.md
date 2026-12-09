# Transformer 残差流

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

从 token ID 追踪到词表 logits，写出每段 Shape 并解释因果遮罩。

## 02 为什么需要这项技术

残差流是各 block 的共享状态。观察分支增量能定位某层在读写什么。

## 03 第一性原理

整数 ID 查 embedding 行，位置向量表达先后。Attention 对各 value 的加权和可跨 token 传输信息。MLP 对每个 token 独立变换。支路增量必须回到相同宽度，才能沿恒等路径继续传递。

## 04 数学公式

R₀=E[token]+P[position]；A=softmax(QKᵀ/√dₕ+M)V；R′=R+A(LN₁(R))；R″=R′+MLP(LN₂(R′))；logits=LN(R₄)Wᵤᵀ。

## 05 变量含义

E/P 是词与位置表，R 是残差，Q/K/V 是查询、键和值。dₕ 为每头宽度，M 的未来位置为负无穷。LN 作逐 token 归一化，Wᵤ 为读出权重。

## 06 手算例子

E[2]=(1,2)，P[0]=(0.1,−0.1)，R=(1.1,1.9)。Attention 加 (0.2,−0.1)，MLP 再加 (0,0.5)，结果 (1.3,2.3)。暂略最终 LN，用读出行 (1,−1) 得 −1。

## 07 张量 Shape

token [2,12]；E [128,64]；位置表 [32,64]；Q/K/V 各 [2,4,12,16]；权重 [2,4,12,12]；MLP 中间 [2,12,128]；残差 [2,12,64]；logits [2,12,128]。

## 08 内存布局

连续 float32 残差的 stride 为 [768,64,1]，每个完整快照 6,144 bytes。QKV 先为 [B,T,3D]，permute 改 stride，合并多头的 reshape 有时会复制。

## 09 完整实验代码

[模型与 Hook](../src/model.py) · [数学函数](../src/geometry.py) · [评估函数](../src/evaluation.py) · [完整实验模块](../experiments/studies.py) · [可运行入口](../experiments/run.py)

当前实验函数的完整实现如下，依赖由上方完整模块导入。

```python
def observe(cfg, device):
    model = TinyTransformer(cfg).to(device).eval()
    tokens = torch.randint(cfg.vocab_size, (2, 12), device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
    points = model.observation_points()
    with ActivationCapture(points) as full:
        logits = model(tokens)
    with ActivationCapture(points, token=-1) as last:
        model(tokens)
    assert all(torch.equal(last.records[key]["value"], row["value"][:, -1])
               for key, row in full.records.items())
    assert not any(module._forward_hooks for module in points.values())
    records = {}
    for key, item in full.records.items():
        mean = item["value"].float().square().mean().sqrt().item()
        records[key] = {k: v for k, v in item.items() if k != "value"}
        records[key]["rms"] = mean
        print(f"{key:26} shape={item['shape']} stride={item['stride']} rms={mean:.5f}")
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss *= 1 if sys.platform == "darwin" else 1024
    memory = {
        "process_peak_rss_bytes": peak_rss,
        "snapshot_bytes_full": sum(row["source_bytes"] for row in records.values()),
        "snapshot_bytes_token": sum(r["value"].numel() * r["value"].element_size() for r in last.records.values()),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "cuda_baseline_allocated_bytes": before if device.type == "cuda" else None,
    }
    stats = {
        "tokens": tokens.cpu().tolist(), "parameters": sum(p.numel() for p in model.parameters()),
        "logits_shape": list(logits.shape), "greedy_token": logits[0, -1].argmax().item(),
        "observation_shapes": {name: row["shape"] for name, row in records.items()},
    }
    maps = {key: full.records[key]["value"][0].tolist() for key in
            ["embedding", "logits"] + [f"blocks.{i}.{stage}" for i in range(cfg.num_layers)
            for stage in ("attention", "mlp", "resid_post")]}
    return model, tokens, stats, {"activation": records, "memory": memory, "cleanup": True, "heatmaps": maps}
```

## 10 代码逐段解释

CausalAttention 分头、遮罩、按 key 轴归一化后拼头；Block 先预归一化再加各自增量；observe 读取显式观察点。

## 11 实际运行命令

```bash
bash experiments/run_mac.sh
```

该命令复跑十组。当前章节读取 outputs/metrics/01.json。远端运行参数见 [README](../README.md)。

## 12 实测输出

Mac M4 CPU · PyTorch 2.8.0 · seed 20261209。[Mac CPU JSON](../outputs/metrics/01.json) · [RTX 4090 JSON](../outputs/remote/metrics/01.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)

| 观察点 | Shape |
| --- | --- |
| token_embedding | [2, 12, 64] |
| embedding | [2, 12, 64] |
| blocks.0.resid_pre | [2, 12, 64] |
| blocks.0.attention | [2, 12, 64] |
| blocks.0.resid_mid | [2, 12, 64] |
| blocks.0.mlp | [2, 12, 64] |
| blocks.0.resid_post | [2, 12, 64] |
| blocks.1.resid_pre | [2, 12, 64] |
| blocks.1.attention | [2, 12, 64] |
| blocks.1.resid_mid | [2, 12, 64] |
| blocks.1.mlp | [2, 12, 64] |
| blocks.1.resid_post | [2, 12, 64] |
| blocks.2.resid_pre | [2, 12, 64] |
| blocks.2.attention | [2, 12, 64] |
| blocks.2.resid_mid | [2, 12, 64] |
| blocks.2.mlp | [2, 12, 64] |
| blocks.2.resid_post | [2, 12, 64] |
| blocks.3.resid_pre | [2, 12, 64] |
| blocks.3.attention | [2, 12, 64] |
| blocks.3.resid_mid | [2, 12, 64] |
| blocks.3.mlp | [2, 12, 64] |
| blocks.3.resid_post | [2, 12, 64] |
| norm | [2, 12, 64] |
| logits | [2, 12, 128] |

参数共 152,448，第一个样本最后 token 的贪心 ID 为 102。

## 13 实验图表

![本节实测图](../outputs/figures/01-residual-flow.png)

[SVG 原图](../outputs/figures/01-residual-flow.svg)

## 14 结果分析

四层的 resid_pre、resid_mid、resid_post 都维持宽度 64。LM Head 扩到 128。随机权重的 RMS 体现幅度响应，argmax ID 没有语言含义。

## 15 常见错误

Softmax 误用 heads 轴会破坏权重解释。尺寸碰巧相等时还应比较序列前缀输出，确认 mask 真的屏蔽未来。

## 16 实际模型研究

真实架构可能用 RMSNorm、RoPE、MoE 或并行分支。解释方向前，先对齐层、token、残差前后和归一化状态。

## 17 GGUF、llama.cpp 与 AI Infra

GGUF 保存模型张量，运行时才分配激活。llama.cpp 的 prefill/decode 图可能采用不同批次布局，桥接前核对 graph 节点与 stride。

## 18 面试问题及参考答案

为什么增加注意力头不必改变残差宽度？各头宽度之和仍为 D，输出投影保持下一层接口。

## 19 练习

改 vocab_size 为 256、num_heads 为 8，预测每头宽度、logits 与 mask Shape，再验证 JSON。

## 20 总结

残差宽度跨层稳定，位置、遮罩和读写点决定向量语义。
