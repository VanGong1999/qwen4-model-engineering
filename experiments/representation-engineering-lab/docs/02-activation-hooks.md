# Activation Hook 与生命周期

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

捕获整层激活和单 token 切片，区分快照字节、进程 RSS 和 GPU 分配峰值。

## 02 为什么需要这项技术

要定位异常 stride、分支饱和或阶段差异，需要一个可重复的观测接口。

## 03 第一性原理

forward hook 在模块返回时访问 output，也能返回替换结果。将布局、数值快照和所有权分开记录，便于定位错误。

## 04 数学公式

Hₜ=H[:,t,:]；bytes(H)=BTD×sizeof(dtype)；RMS(H)=sqrt(mean(H²))。

## 05 变量含义

H 为激活，B/T/D 为批次、长度和通道，t 是 token 索引，RMS 为幅度统计。

## 06 手算例子

[2,12,64] 的 float32 有 1,536 个元素、6,144 bytes。取最后 token 得 [2,64]、512 bytes。保留 view 可能使原 storage 存活。

## 07 张量 Shape

完整 [B,T,D]；按位置后 [B,D]；最后 logits 为 [B,T,V]。每张热力图为第一个 batch 的 [T,D] 或 [T,V]。

## 08 内存布局

先 detach，切片后显式 copy 到 CPU。detach 自身不分配新 storage。逐层抓取会增加设备传输，RSS 包括运行时开销。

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

ActivationCapture 管理 RemovableHandle。observe 在同输入上做两次前向，逐点对齐最后 token；测试覆盖异常退出。

## 11 实际运行命令

```bash
bash experiments/run_mac.sh
```

该命令复跑十组。当前章节读取 outputs/metrics/02.json。远端运行参数见 [README](../README.md)。

## 12 实测输出

Mac M4 CPU · PyTorch 2.8.0 · seed 20261209。[Mac CPU JSON](../outputs/metrics/02.json) · [RTX 4090 JSON](../outputs/remote/metrics/02.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)

| 点位 | Shape | RMS |
| --- | --- | --- |
| embedding | [2, 12, 64] | 1.3591 |
| blocks.0.attention | [2, 12, 64] | 0.18775 |
| blocks.0.mlp | [2, 12, 64] | 0.20743 |
| blocks.3.resid_post | [2, 12, 64] | 1.5038 |
| logits | [2, 12, 128] | 0.57649 |

| 内存指标 | 实测值（字节） |
| --- | --- |
| process_peak_rss_bytes | 221265920 |
| snapshot_bytes_full | 153600 |
| snapshot_bytes_token | 12800 |
| cuda_peak_allocated_bytes | CPU 不适用 |
| cuda_baseline_allocated_bytes | CPU 不适用 |

清理通过 True。

## 13 实验图表

![本节实测图](../outputs/figures/02-activation-heatmaps.png)

[SVG 原图](../outputs/figures/02-activation-heatmaps.svg)

## 14 结果分析

CPU 快照字节可确定。进程 RSS 是累计峰值，CUDA 峰值需与重置前的已分配量对照，系统总显存是另一口径。

## 15 常见错误

异常后遗漏 remove 让下一批也被记录。长期存 GPU 引用会占用显存。频繁拷贝和同步可污染性能基准。

## 16 实际模型研究

Hugging Face 的 output_hidden_states 返回架构约定的边界，例如 embedding 和各层结果。Hook 能下钻到 attention、MLP 或精确残差节点，也要适配 tuple 或字典输出。

## 17 GGUF、llama.cpp 与 AI Infra

llama.cpp Graph Callback 面向 GGML 计算图节点并可涉及 backend 拷贝。PyTorch Hook 面向 Python 模块边界；两者都要确认真实节点、布局与寿命。

## 18 面试问题及参考答案

为什么同样一次 forward，报告显存峰值会不同？缓存、同步、重置点和快照复制都可能改变峰值。

## 19 练习

将 token 改为 3；故意在 with 内抛异常，再查看所有模块的 forward hooks 计数。

## 20 总结

挂载点定义观测语义，快照策略定义内存成本，with 限定生命周期。
