"""Write measured router coverage and expert-selection summaries."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import shutil
import statistics

from model_surgery import EXPERT_TENSOR, LAYER

REPORTS = Path("reports")
OUTPUTS = Path("outputs")
FILES = ("expert_count.npz", "routing_mass.npz", "expert_output_norm.npz", "reap_scores.npz", "task_scores.npz")


def load(path):
    return json.loads(path.read_text())


def write_layout():
    meta = load(REPORTS / "gguf_metadata.json")
    sizes = load(REPORTS / "model_size_breakdown.json")
    lines = [
        "# GGUF 专家张量布局", "",
        f"架构 `qwen4exp`。文件中的专家总宽度 {sizes['expert_count']}，Top-K {sizes['top_k']}。",
        f"含专家张量的层号共 {len(sizes['expert_layers'])} 层。量化类型、真实偏移与字节请查阅 `tensor_inventory.csv`。",
        "", "| 分片 | 张量对齐 | 数据起点 | 逻辑文件字节 |", "| --- | ---: | ---: | ---: |",
    ]
    for shard in meta:
        lines.append(f"| `{shard['shard']}` | {shard['alignment']} | {shard['data_start']:,} | {shard['file_bytes']:,} |")
    lines.extend(["", "| 区域 | Tensor payload (bytes) | 元素数 |", "| --- | ---: | ---: |"])
    for category, size in sorted(sizes["tensor_bytes"].items()):
        lines.append(f"| {category} | {size:,} | {sizes['stored_elements'][category]:,} |")
    tensors = defaultdict(dict)
    auxiliary = defaultdict(list)
    with (REPORTS / "tensor_inventory.csv").open() as stream:
        for row in csv.DictReader(stream):
            match = LAYER.fullmatch(row["tensor"])
            if match:
                index = int(match[1])
                tensors[index][match[2]] = row
                if EXPERT_TENSOR.fullmatch(row["tensor"]) and match[2].endswith((".bias", ".scale", ".input_scale")):
                    auxiliary[index].append(match[2])
            elif row["tensor"] == "per_layer_token_embd.weight":
                lines.extend(["", f"独立 PLE 表 `{row['tensor']}` 采用 {row['quantization']}，"
                                  f"形状为 `{row['shape_ggml']}`，张量负载为 {int(row['bytes']):,} 字节。"])
    recurrent = meta[0]["fields"]["qwen4exp.attention.recurrent_layers"]
    block_count = meta[0]["fields"]["qwen4exp.block_count"]
    mtp_layers = meta[0]["fields"]["qwen4exp.nextn_predict_layers"]
    lines.extend([
        "", "量化栈采用 GGML 最外侧专家维度。Router、Gate、Up 与 Down 使用统一保留集合。"
        "共享专家、Attention、PLE 和其他张量的量化负载按原始字节保留。",
        "", "Router 的 GGML 形状为 `[2048,256]`，Gate 与 Up 为 `[2048,512,256]`，"
        "Down 为 `[512,2048,256]`。共享专家投影宽度为 512，使用单独的 sigmoid 门控。",
        "", "| 层 | Attention | Router | Routed Gate / Up / Down | Shared Gate / Up / Down | Routed Bias / Scale |",
        "| ---: | --- | --- | --- | --- | --- |",
    ])
    for index in sizes["expert_layers"]:
        layer = tensors[index]
        kind = "Gated DeltaNet" if recurrent[index] else "Qwen Sparse Attention"
        if index >= block_count - mtp_layers:
            kind += "（MTP）"
        router = layer["ffn_gate_inp.weight"]["quantization"]
        routed_names = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"]
        if "ffn_gate_up_exps.weight" in layer:
            routed_names = ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"]
        routed = " / ".join(layer[name]["quantization"] for name in routed_names)
        shared = " / ".join(layer[f"ffn_{name}_shexp.weight"]["quantization"] for name in ("gate", "up", "down"))
        extra = ", ".join(auxiliary[index]) or "无"
        lines.append(f"| {index} | {kind} | {router} | {routed} | {shared} | {extra} |")
    (REPORTS / "expert_tensor_layout.md").write_text("\n".join(lines) + "\n")


def write_profile(profile):
    source = OUTPUTS / f"profile-{profile}"
    for filename in FILES:
        shutil.copy2(source / filename, OUTPUTS / filename)
    selection_names = {
        "expert_selection_mixed_224E.json": "expert_selection_224E.json",
        "expert_selection_task_192E.json": "expert_selection_192E.json",
        "expert_selection_mixed_192E.json": "expert_selection_mixed_192E.json",
    }
    for original, target in selection_names.items():
        shutil.copy2(source / original, OUTPUTS / target)
    support = load(REPORTS / f"profile-{profile}/expert_coverage.json")
    shutil.copy2(REPORTS / f"profile-{profile}/expert_coverage.json", REPORTS / "expert_coverage.json")
    lines = ["# Router Profiling", "",
             "原生 chat template 配合 teacher-forced 前向。每个主干层验证专家选中次数为实际 token 数乘以 Top-K。",
             "按任务、输入与参考输出 token、split-half 累计。路由质量采用最终归一化权重。",
             "", "| 阶段 | 输入 token | 参考输出 token | 层覆盖率中位数 | 层覆盖率最小值 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for count in (16, 64, 128, 512):
        path = OUTPUTS / f"profile-{count}.json"
        if not path.exists():
            continue
        raw = load(path)
        coverage = load(REPORTS / f"profile-{count}/expert_coverage.json")
        first = sum(row["input_tokens"] for row in raw["samples"])
        total = sum(row["tokens"] for row in raw["samples"])
        lines.append(f"| {count} | {first:,} | {total-first:,} | {coverage['median_coverage']:.1%} | {coverage['min_coverage']:.1%} |")
    lines.extend(["", "专家内的 REAP 分数是归一化路由权重乘未聚合 Down 输出向量 L2 范数后，按选中次数取均值。",
                  f"最终采用 {profile} 条校准。主候选以 Routing Mass 选专家。"])
    (REPORTS / "router_profiling.md").write_text("\n".join(lines) + "\n")
    lines = ["# 专家选择", "",
             "224E 用于工程加载验证。192E 使用两个匹配专家数的方案，分别比较混合校准和任务权重。",
             "专家索引按源索引升序排列，文件中记录源索引、目标索引和评分。MTP 层标记固定前缀，评分为 null。",
             "", "| 每层保留专家 | 混合 split-half 中位重合率 | 专项 split-half 中位重合率 | 混合与专项中位重合率 |",
             "| ---: | ---: | ---: | ---: |"]
    for count, metric in support["comparison"].items():
        names = ("mixed_split_half_overlap", "task_split_half_overlap", "mixed_vs_task_overlap")
        lines.append(f"| {count} | " + " | ".join(f"{statistics.median(metric[name]):.1%}" for name in names) + " |")
    lines.extend(["", "不同评分算法的逐层保留集合重合率记录在 `expert_coverage.json`。"])
    (REPORTS / "expert_selection.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=int)
    args = parser.parse_args()
    write_layout()
    if args.profile is not None:
        write_profile(args.profile)


if __name__ == "__main__":
    main()
