# Activation Steering

[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)

## 01 学习目标

限定干预层与 token，度量隐藏状态、logits、概率和非目标变化。

## 02 为什么需要这项技术

限定作用域的运行时干预便于设置反事实对照，观察影响是否沿后续 block 传播。

## 03 第一性原理

在残差位置加 αu；靠前的变化还经过更多 attention、MLP 和 LN。线性 probe 仅用来读出人工坐标。

## 04 数学公式

h′=h+αu；s=σ(hfinal·u)；TV(p,q)=0.5Σ|pᵢ−qᵢ|；logits RMS=√mean((z′−z)²)。

## 05 变量含义

h 是激活，u 是人工单位方向，α 是强度，s 为 probe，z/z′ 为前后 logits，p/q 是 Softmax 概率。

## 06 手算例子

h=(1,2)，u=(1,0)，α=2，得 (3,2)。L2 改变 2，sigmoid 从 .731 升至 .953；余弦 7/√65≈.868。

## 07 张量 Shape

Hook 输出 [B,T,D]，仅更新最后一个 token [B,D]，词表 logits [B,128]。非目标 TV 使用索引 2…127 上的条件概率。

## 08 内存布局

clone 后按切片写入，避免共享引用被原位修改。方向和激活须同设备同 dtype。观察快照另复制到 CPU。

## 09 完整实验代码

[模型与 Hook](../src/model.py) · [数学函数](../src/geometry.py) · [评估函数](../src/evaluation.py) · [完整实验模块](../experiments/studies.py) · [可运行入口](../experiments/run.py)

当前实验函数的完整实现如下，依赖由上方完整模块导入。

```python
def steering_study(model, tokens, g):
    direction = unit(torch.randn(model.cfg.hidden_size, generator=g)).to(tokens.device)
    d = direction * 1.0
    with ActivationCapture({"last": model.blocks[-1].resid_post}, token=-1) as base:
        normal = model(tokens)[:, -1]
    initial = base.records["last"]["value"].to(tokens.device)
    rows = []
    for layer in (0, 1, model.cfg.num_layers-1):
        for alpha in (-4, -2, -1, 0, 1, 2, 4):
            def steer(_module, _args, output):
                change = output.clone()
                change[:, -1] += alpha * d
                return change

            handle = model.blocks[layer].resid_post.register_forward_hook(steer)
            try:
                with ActivationCapture({"last": model.blocks[-1].resid_post}, token=-1) as hook:
                    changed = model(tokens)[:, -1]
            finally:
                handle.remove()
            state = hook.records["last"]["value"].to(tokens.device)
            p, q = normal.softmax(-1), changed.softmax(-1)
            rows.append({
                "layer": layer, "alpha": alpha, "hidden_l2_change": (state - initial).norm(dim=-1).mean().item(),
                "hidden_cosine": F.cosine_similarity(state, initial).mean().item(),
                "logits_rms_change": (changed - normal).square().mean().sqrt().item(),
                "probability_total_variation": (0.5 * (q-p).abs().sum(-1)).mean().item(),
                "style_probe_probability": (state @ d).sigmoid().mean().item(),
                "non_target_conditional_tv": (0.5 * (changed[:, 2:].softmax(-1) - normal[:, 2:].softmax(-1)).abs().sum(-1)).mean().item(),
                "kl": kl_logits(normal, changed).mean().item(),
            })
    clean = torch.equal(model(tokens)[:, -1], normal)
    return {"sweep": rows, "baseline_restored": clean, "scope": "synthetic linear probe and untrained model"}
```

## 10 代码逐段解释

基准前向后逐层遍历七档 α，finally 移除 Hook，观察统一的最后层位置，最终核对完整恢复。

## 11 实际运行命令

```bash
bash experiments/run_mac.sh
```

该命令复跑十组。当前章节读取 outputs/metrics/05.json。远端运行参数见 [README](../README.md)。

## 12 实测输出

Mac M4 CPU · PyTorch 2.8.0 · seed 20261209。[Mac CPU JSON](../outputs/metrics/05.json) · [RTX 4090 JSON](../outputs/remote/metrics/05.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)

| 层 | α | Hidden L2 | 隐藏余弦 | Logits RMS | 概率 TV | Probe | 非目标 TV |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | -4 | 4.2186 | 0.95001 | 0.18117 | 0.070652 | 0.0010947 | 0.070496 |
| 0 | 0 | 0 | 1 | 0 | 0 | 0.062952 | 0 |
| 0 | 4 | 4.2691 | 0.9353 | 0.2147 | 0.088022 | 0.79882 | 0.088193 |
| 1 | -4 | 4.0257 | 0.95481 | 0.17305 | 0.067652 | 0.0012723 | 0.067777 |
| 1 | 0 | 0 | 1 | 0 | 0 | 0.062952 | 0 |
| 1 | 4 | 4.0351 | 0.94202 | 0.20431 | 0.08425 | 0.76502 | 0.084875 |
| 3 | -4 | 4 | 0.9569 | 0.16844 | 0.066882 | 0.0012355 | 0.066816 |
| 3 | 0 | 0 | 1 | 0 | 0 | 0.062952 | 0 |
| 3 | 4 | 4 | 0.94247 | 0.20123 | 0.08523 | 0.77482 | 0.085555 |

清理后的基准恢复 True。

## 13 实验图表

![本节实测图](../outputs/figures/05-steering.png)

[SVG 原图](../outputs/figures/05-steering.svg)

## 14 结果分析

相同 α 可同时改善人工 probe 并改变非目标分布。比较 α=0、正负强度和不同层，随机 token 的得分没有语言质量含义。

## 15 常见错误

错误挂载点或对所有 token 注入都会改变问题。比较 TV 前明确全词表还是条件分布。移除 Hook 后必须复跑。

## 16 实际模型研究

CAA 论文在 Llama 2 Chat 的评估中研究激活加法。这里验证的是随机模型中的数值响应。参见 [CAA 论文](https://arxiv.org/abs/2312.06681)。

## 17 GGUF、llama.cpp 与 AI Infra

Runtime Steering 的激活编辑和请求同寿命。永久权重编辑改变版本与产物，需要另做回滚、验收和量化测试。

## 18 面试问题及参考答案

为何要有 α=0？它测量 Hook、复制和日志自身是否引入输出变化。

## 19 练习

改为只写第 0 个 token，比较后序晚一点的 token 和本来不受该层影响的输出位置。

## 20 总结

固定输入和作用域，报告目标、非目标及恢复结果。
