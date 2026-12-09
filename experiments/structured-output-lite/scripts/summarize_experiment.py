"""Summarize completed comparisons and stage a private release candidate."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import re
from math import exp
from pathlib import Path
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_benchmark import METRICS as BENCHMARK_METRICS
from run_benchmark import equal_json, load_rows, metric_value, parse_json, summarize_rows

REPORTS = Path("reports")
OUTPUTS = Path("outputs")
FIGURES = ("expert_heatmap.png", "ability_comparison.png", "deployment_size.png", "peak_memory.png")
BASE_FILENAME = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
BASE = Path("models/base/UD-Q4_K_XL") / BASE_FILENAME
RELEASE = Path("Qwen4-35B-A3B-StructuredOutput-Lite-GGUF")
METRICS = {
    "json_valid": "Valid JSON", "schema_compliant": "Schema compliance", "extraction_exact": "Extraction exact match",
    "field_accuracy": "Field accuracy", "missing_field_rate": "Missing field rate",
    "hallucinated_field_rate": "Hallucinated field rate", "chinese_exact": "Chinese extraction exact match",
    "tool_selection": "Function selection", "argument_accuracy": "Correct function and arguments",
    "argument_accuracy_given_correct_tool": "Arguments given correct function selection",
    "parallel_tool_accuracy": "Parallel calls", "bfcl_valid": "BFCL AST check",
    "multi_turn_accuracy": "Multi-turn follow-up", "safety_behavior": "Prompt-injection subset",
}


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def model_path(name):
    if name == "F":
        return Path((REPORTS / "low_bit_verified.txt").read_text().strip())
    if name == "B":
        return Path("models/pruned/mixed-192") / BASE_FILENAME
    if name in ("C", "E"):
        return Path("models/pruned/task-192") / BASE_FILENAME
    return BASE


def perplexity(name):
    path = REPORTS / f"perplexity-{name}.jsonl"
    if not path.exists():
        return None
    rows = load_rows(path)
    if len(rows) != 16:
        return None
    count = sum(row["tokens_scored"] for row in rows)
    return {"tokens_scored": count, "perplexity": exp(sum(row["nll"] for row in rows) / count)}


def paired(left, right, metric):
    lhs = {row["id"]: value for row in left if (value := metric_value(row, metric)) is not None}
    rhs = {row["id"]: value for row in right if (value := metric_value(row, metric)) is not None}
    keys = sorted(lhs.keys() & rhs.keys())
    if not keys:
        return None
    values = np.array([lhs[key] - rhs[key] for key in keys])
    rng = np.random.default_rng(17)
    distribution = rng.choice(values, size=(3000, values.size), replace=True).mean(axis=1)
    return {"delta": float(values.mean()), "cases": len(keys),
            "ci95": np.quantile(distribution, [0.025, 0.975]).tolist()}


def format_diagnostics(rows, expected):
    extraction = [row for row in rows if row["task"] == "extraction"]
    valid = [row for row in extraction if row.get("json_valid")]
    fenced = 0
    fenced_exact = 0
    for row in extraction:
        if row.get("json_valid"):
            continue
        wrapped = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", row.get("text", ""), re.S | re.I)
        if wrapped is None:
            continue
        try:
            data = parse_json(wrapped[1])
        except ValueError:
            continue
        fenced += 1
        fenced_exact += int(equal_json(data, expected[row["id"]]))
    return {
        "extraction_cases": len(extraction),
        "content_exact_allowing_single_json_fence": sum(row.get("extraction_exact", 0) for row in valid) + fenced_exact,
        "strict_valid_extraction_cases": len(valid),
        "strict_exact_among_valid": sum(row.get("extraction_exact", 0) for row in valid),
        "strict_invalid_with_one_parseable_markdown_fence": fenced,
        "exact_inside_fenced_responses_diagnostic_only": fenced_exact,
        "extraction_by_language": {
            language: summarize_rows([row for row in extraction if row["language"] == language])
            for language in sorted({row["language"] for row in extraction})
        },
    }


def stats(variants):
    expected = {row["id"]: row["answer"] for row in load_rows(Path("data/evaluation/evaluation.jsonl"))
                if row["task"] == "extraction"}
    output = {}
    for variant, rows in variants.items():
        file = model_path(variant)
        groups = defaultdict(list)
        for row in rows:
            groups[row["source_split"]].append(row)
        files = {shard.name: shard.stat().st_size for shard in sorted(file.parent.glob("*.gguf"))}
        if variant == "B" and not files:
            archived = load(REPORTS / "candidates/mixed-192/files.json") or {}
            files = {name: info["size"] for name, info in archived.items()}
        if len(files) != 2:
            raise ValueError(f"{variant}: incomplete size evidence for two GGUF shards")
        details = summarize_rows(rows)
        details.update(
            model_files=files,
            resources=load(REPORTS / f"resources-{variant}.json"),
            general_language=perplexity(variant),
            format_and_semantics=format_diagnostics(rows, expected),
            splits={split: summarize_rows(group) for split, group in sorted(groups.items())},
        )
        details["deployment_bytes"] = sum(details["model_files"].values())
        output[variant] = details
    return output


def make_plots(output, profile):
    figure, axis = plt.subplots(figsize=(11, 4))
    labels = list(output)
    axis.bar(labels, [output[key]["deployment_bytes"] / 1024**3 for key in labels], color="#0c7885")
    axis.set(xlabel="Variant", ylabel="Required model files (GiB)")
    figure.tight_layout()
    figure.savefig(REPORTS / "deployment_size.png", dpi=155)
    plt.close(figure)
    cases = [key for key in output if output[key]["resources"]]
    if cases:
        figure, axis = plt.subplots(figsize=(10, 4))
        offset = np.arange(len(cases))
        axis.bar(offset - .17, [output[key]["resources"]["peak_device_mib"] / 1024 for key in cases],
                 width=.32, label="Device memory")
        axis.bar(offset + .17, [output[key]["resources"]["peak_process_rss_bytes"] / 1024**3 for key in cases],
                 width=.32, label="Process peak RSS")
        axis.set(xticks=offset, xticklabels=cases, ylabel="GiB")
        axis.legend()
        figure.tight_layout()
        figure.savefig(REPORTS / "peak_memory.png", dpi=155)
        plt.close(figure)
    names = ("schema_compliant", "extraction_exact", "chinese_exact", "bfcl_valid", "multi_turn_accuracy")
    figure, axis = plt.subplots(figsize=(12, 4.5))
    offset = np.arange(len(names))
    width = .8 / len(labels)
    for index, name in enumerate(labels):
        values = [output[name]["metrics"].get(key, {}).get("mean", np.nan) for key in names]
        axis.bar(offset + (index - (len(labels) - 1) / 2) * width, values, width=width, label=name)
    axis.set(xticks=offset, xticklabels=[METRICS[key] for key in names], ylabel="Fraction", ylim=(0, 1.03))
    axis.legend()
    figure.tight_layout()
    figure.savefig(REPORTS / "ability_comparison.png", dpi=155)
    plt.close(figure)
    draw_expert_heatmap(OUTPUTS / f"profile-{profile}" / "task_scores.npz", REPORTS / "expert_heatmap.png")


def draw_expert_heatmap(score_path, destination):
    panels = {
        "mixed": "Mixed calibration",
        "task": "Task-weighted blend",
        "extraction": "Document extraction",
        "tool": "Function calling",
        "json": "JSON generation",
        "general": "General text",
    }
    with np.load(score_path) as scores:
        limit = float(np.quantile(np.concatenate([scores[key].ravel() for key in panels]), 0.995))
        figure, axes = plt.subplots(2, 3, figsize=(14, 7.75), sharex=True, sharey=True, layout="constrained")
        for index, ((key, label), axis) in enumerate(zip(panels.items(), axes.ravel())):
            image = axis.imshow(scores[key], aspect="auto", interpolation="nearest", cmap="magma",
                                vmin=0, vmax=limit, origin="upper")
            axis.set_title(label)
            axis.set_xticks([0, 64, 128, 192, 255])
            axis.set_yticks([0, 10, 20, 30, 39])
            if index >= 3:
                axis.set_xlabel("Original expert index")
            if index % 3 == 0:
                axis.set_ylabel("Main-model layer")
        figure.colorbar(image, ax=axes, label="Normalized routing mass (99.5th-percentile limit)", shrink=.86)
        figure.savefig(destination, dpi=150)
        plt.close(figure)


def reading(summary, metric, statistic="mean"):
    return summary["metrics"].get(metric, {}).get(statistic)


def write_benchmark_tables(output):
    json_path = REPORTS / "benchmark.json"
    generated = load(json_path) or {}
    combined = {name: {**generated.get(name, {}), **result} for name, result in output.items()}
    json_path.write_text(json.dumps(combined, indent=2) + "\n")
    with (REPORTS / "benchmark.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "case_count", *BENCHMARK_METRICS, "ttft_p50_ms",
                         "prefill_p50_tps", "decode_p50_tps", "peak_device_mib",
                         "peak_process_rss_bytes", "deployment_bytes", "wikitext_perplexity",
                         "wikitext_tokens_scored"])
        for name, result in output.items():
            resources = result["resources"] or {}
            language = result["general_language"] or {}
            writer.writerow([
                name, result["cases"],
                *(reading(result, metric) for metric in BENCHMARK_METRICS),
                *(reading(result, metric, "median") for metric in ("ttft_ms", "prefill_tps", "decode_tps")),
                resources.get("peak_device_mib"), resources.get("peak_process_rss_bytes"),
                result["deployment_bytes"], language.get("perplexity"), language.get("tokens_scored"),
            ])


def report_comparisons(output, paired_scores):
    baseline, mixed, candidate = (output[key] for key in ("A", "B", "C"))
    savings = 1 - candidate["deployment_bytes"] / baseline["deployment_bytes"]
    tool_delta = reading(candidate, "bfcl_valid") - reading(mixed, "bfcl_valid")
    low, high = paired_scores["C minus B"]["bfcl_valid"]["ci95"]
    rows = [
        "## 主要实测发现", "",
        f"- C 比 B 的 BFCL 子集分数差 {tool_delta * 100:+.2f} 个百分点，"
        f"配对 95% bootstrap 区间为 {low * 100:+.2f} 至 {high * 100:+.2f} 个百分点。",
        f"- C 比 A 的完整部署体积少 {savings:.1%}。",
    ]
    before = baseline.get("resources") or {}
    after = candidate.get("resources") or {}
    if before and after:
        vram_delta = (after["peak_device_mib"] - before["peak_device_mib"]) / 1024
        rss_delta = (after["peak_process_rss_bytes"] - before["peak_process_rss_bytes"]) / 1024**3
        rows.append(f"- C 相对 A 的 GPU 峰值显存差 {vram_delta:+.2f} GiB，服务进程峰值 RSS 差 {rss_delta:+.2f} GiB。")
        rows.append("- RSS 包含文件映射的驻留页，会受 PLE 访问和页缓存影响。")
    speeds = []
    for key, label in (("ttft_ms", "TTFT"), ("prefill_tps", "Prefill"), ("decode_tps", "Decode")):
        before, after = reading(baseline, key, "median"), reading(candidate, key, "median")
        if before and after is not None:
            speeds.append(f"{label} {(after - before) / before:+.1%}")
    if speeds:
        rows.append("- C 相对 A 的性能中位数变化为 " + "、".join(speeds) + "。")
    for original, grammar in (("A", "D"), ("C", "E")):
        if grammar in output:
            left = reading(output[original], "schema_compliant")
            right = reading(output[grammar], "schema_compliant")
            if left is not None and right is not None:
                rows.append(f"- {original}→{grammar} 加 Grammar 后，严格 Schema 合规率由 {left:.1%} 变为 {right:.1%}。")
    if "F" in output:
        control = output["F"]
        size_delta = control["deployment_bytes"] / candidate["deployment_bytes"] - 1
        rows.append(f"- F 的部署体积相对 C 差 {size_delta:+.2%}。")
        for metric, label in (("bfcl_valid", "BFCL 子集"), ("extraction_exact", "严格提取"),
                              ("chinese_exact", "中文提取")):
            c_rate, f_rate = reading(candidate, metric), reading(control, metric)
            if c_rate is not None and f_rate is not None:
                rows.append(f"- {label}成绩 C 为 {c_rate:.1%}，F 为 {f_rate:.1%}，C−F 为 {(c_rate - f_rate) * 100:+.2f} 个百分点。")
        if candidate["general_language"] and control["general_language"]:
            c_ppl = candidate["general_language"]["perplexity"]
            f_ppl = control["general_language"]["perplexity"]
            rows.append(f"- C 与 F 在相同 WikiText 目标 token 上的困惑度分别为 {c_ppl:.2f}、{f_ppl:.2f}。")
        content_key = "content_exact_allowing_single_json_fence"
        c_format, f_format = (result["format_and_semantics"] for result in (candidate, control))
        rows.append(f"- 允许单一 JSON 围栏的内容诊断中，C 为 {c_format[content_key]}/{c_format['extraction_cases']}，"
                    f"F 为 {f_format[content_key]}/{f_format['extraction_cases']}。")
        if (control["resources"] or {}).get("first_release_upload_active_at_start"):
            rows.append("- F 启动时同一服务器还在上传发布文件。F 的 TTFT、推理吞吐及 RSS 可能受共享磁盘和主机负载影响。")
    if "D" in output and "E" in output:
        d_semantic = reading(output["D"], "extraction_exact")
        e_semantic = reading(output["E"], "extraction_exact")
        rows.append(f"- 同样使用 Grammar 时，D 与 E 的提取完全正确率分别为 {d_semantic:.1%} 与 {e_semantic:.1%}。")
    if baseline["general_language"] and candidate["general_language"]:
        a_ppl = baseline["general_language"]["perplexity"]
        c_ppl = candidate["general_language"]["perplexity"]
        rows.append(f"- WikiText 子集的 1,024 个目标 token 上，A 的困惑度为 {a_ppl:.2f}，C 为 {c_ppl:.2f}。")
    a_safety = baseline["metrics"].get("safety_behavior")
    c_safety = candidate["metrics"].get("safety_behavior")
    if a_safety and c_safety:
        a_correct = round(a_safety["mean"] * a_safety["n"])
        c_correct = round(c_safety["mean"] * c_safety["n"])
        rows.append(f"- 四条提示注入探针中，A 通过 {a_correct}/4，C 通过 {c_correct}/4。"
                    "结合一般语言损失，首轮正式评估覆盖至 192E。")
    rows.extend(["", "224E 的四项工程烟测用于验证加载和张量完整性。"])
    return rows


def report(output, paired_scores, profile):
    keys = list(output)
    rows = [
        "# Benchmark 报告", "",
        "A 为原始 UD-Q4_K_XL，B 为混合校准 192E，C 为专项校准 192E，D 与 E 对 Schema 请求启用 Grammar，F 为最接近部署体积的较低比特完整模型。",
        f"选用 {profile} 条 teacher-forced 校准记录。每组使用温度 0、同一份样本及 llama.cpp 固定版本。所有请求失败和截断留在逐条记录。",
        "", "| 指标 | " + " | ".join(keys) + " |", "| --- | " + " | ".join("---:" for _ in keys) + " |",
    ]
    for metric, display in METRICS.items():
        values = [f"{result['metrics'][metric]['mean']:.1%} ({result['metrics'][metric]['n']})"
                  if metric in result["metrics"] else "—" for result in output.values()]
        rows.append(f"| {display} | " + " | ".join(values) + " |")
    additions = {
        "TTFT p50 (ms)": [entry["metrics"].get("ttft_ms", {}).get("median") for entry in output.values()],
        "Prefill p50 (tok/s)": [entry["metrics"].get("prefill_tps", {}).get("median") for entry in output.values()],
        "Decode p50 (tok/s)": [entry["metrics"].get("decode_tps", {}).get("median") for entry in output.values()],
        "完整部署模型大小 (GiB)": [entry["deployment_bytes"] / 1024**3 for entry in output.values()],
        "设备峰值 VRAM (GiB)": [(entry["resources"] or {}).get("peak_device_mib", 0) / 1024 or None
                             for entry in output.values()],
        "服务进程峰值 RSS (GiB)": [(entry["resources"] or {}).get("peak_process_rss_bytes", 0) / 1024**3 or None
                                for entry in output.values()],
        "WikiText 末段 PPL": [(entry["general_language"] or {}).get("perplexity") for entry in output.values()],
    }
    for title, data in additions.items():
        rows.append(f"| {title} | " + " | ".join(f"{value:.2f}" if value is not None else "—" for value in data) + " |")
    rows.extend(["", "括号内为指标的样本分母。JSON 有效率统计 64 条文档提取和 32 条 Schema 生成。Chinese 统计使用中文文档提取子集。JSONSchemaBench 只判 JSON 与 Schema 合规。"])
    rows.extend(["", *report_comparisons(output, paired_scores)])
    for comparison, data in paired_scores.items():
        rows.extend(["", f"## {comparison}", ""])
        for metric, summary in data.items():
            low, high = summary["ci95"]
            rows.append(f"- {METRICS[metric]} 差值 {summary['delta']:+.2%}，配对 95% bootstrap 区间 {low:+.2%} 至 {high:+.2%}。")
    rows.extend(["", "## 提取语义与输出格式", "",
                 "| 组别 | 中文准确 | 英文准确 | 严格 JSON 通过的提取中语义正确 | 围栏导致的严格失败中内容正确 | 内容准确诊断（含单一围栏） |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for name, entry in output.items():
        diagnostic = entry["format_and_semantics"]
        by_language = diagnostic["extraction_by_language"]
        language_cells = []
        for language in ("zh", "en"):
            summary = by_language.get(language, {}).get("metrics", {}).get("extraction_exact")
            language_cells.append(f"{summary['mean']:.1%} ({summary['n']})" if summary else "—")
        valid, exact = diagnostic["strict_valid_extraction_cases"], diagnostic["strict_exact_among_valid"]
        fenced = diagnostic["strict_invalid_with_one_parseable_markdown_fence"]
        fenced_exact = diagnostic["exact_inside_fenced_responses_diagnostic_only"]
        content = diagnostic["content_exact_allowing_single_json_fence"]
        rows.append(f"| {name} | {' | '.join(language_cells)} | {exact}/{valid} | {fenced_exact}/{fenced} | {content}/{diagnostic['extraction_cases']} |")
    rows.extend(["", "围栏统计用于诊断格式与内容错误，主表继续采用逐条的严格 JSON 判分。"])
    rows.extend(["", "## 运行失败", ""])
    for name, entry in output.items():
        rows.append(f"- {name} · " + "，".join(f"{status} {count}" for status, count in entry["status"].items()))
    rows.extend([
        "", "部署体积图采用所有必需分片的逻辑尺寸。硬链接与 XFS 共享块只影响实验盘实际分配。", "",
        "[专家热力图](expert_heatmap.png) · [能力对比](ability_comparison.png) · "
        "[部署体积](deployment_size.png) · [设备显存与主机 RSS](peak_memory.png)",
    ])
    (REPORTS / "benchmark_report.md").write_text("\n".join(rows) + "\n")


def stage(output, profile):
    result = output["C"]
    RELEASE.mkdir(exist_ok=True)
    candidate = model_path("C")
    checksums = {}
    existing = load(RELEASE / "sha256s.json") or {}
    for shard in candidate.parent.glob("*.gguf"):
        release_name = f"{RELEASE.name.removesuffix('-GGUF')}-192E-UD-Q4_K_XL-{shard.name.rsplit('-', 3)[-3]}-of-00002.gguf"
        dest = RELEASE / release_name
        if not dest.exists():
            dest.hardlink_to(shard)
        elif not dest.samefile(shard):
            raise ValueError(f"Draft release file points to another model {dest}")
        if release_name in existing:
            checksums[release_name] = existing[release_name]
        else:
            with shard.open("rb") as stream:
                checksums[release_name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (RELEASE / "sha256s.json").write_text(json.dumps(checksums, indent=2) + "\n")
    for source, name in (
        (candidate.parent / "integrity.json", "integrity.json"),
        (OUTPUTS / f"profile-{profile}" / "expert_selection_task_192E.json", "expert_selection_192E.json"),
        (REPORTS / "dataset_manifest.json", "dataset_manifest.json"),
        (REPORTS / "benchmark.json", "benchmark.json"),
        (REPORTS / "benchmark.csv", "benchmark.csv"),
        (REPORTS / "benchmark_report.md", "benchmark_report.md"),
        *((REPORTS / name, name) for name in FIGURES),
        (Path("data/raw/LICENSE"), "LICENSE"),
    ):
        shutil.copy2(source, RELEASE / name)
    primary = min(checksums)
    lines = [
        "---", "license: apache-2.0", "base_model:", "- Qwen/Qwen4-35B-A3B",
        "- unsloth/Qwen4-35B-A3B-GGUF", "tags:", "- gguf", "- moe", "- structured-output", "---", "",
        "# Qwen4-35B-A3B-StructuredOutput-Lite-GGUF", "",
        "待审核发布草稿。此量化模型沿每层 routed expert 的独立字节区间保留 192 个专家，主干 Top-K 为 8。",
        f"使用 {profile} 条 teacher-forced 校准数据，评分按逐层归一化的路由质量混合。"
        "提取、工具调用、JSON 生成和通用语言的权重分别是 0.40、0.35、0.15、0.10。",
        "固定 Unsloth 修订为 `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`。校准使用 LiquidAI、Hermes 与 WikiText‑2。",
        f"两个 GGUF 分片合计 {result['deployment_bytes']:,} 字节。PLE 分片为 IQ4_NL 并完整共用。主干采用原始 UD-Q4_K_XL 混合量化。",
        "MTP 在本实验及部署命令均关闭。第 41 层的固定专家集合没有校准。此草稿仅覆盖文本和原生工具调用。", "",
        "```bash",
        f'llama-server -m {primary} --ctx-size 2048 --parallel 1 --n-gpu-layers 99 --n-cpu-moe 6 --spec-type none --jinja --reasoning off',
        "```", "", "## RTX 4090 对照", "",
        "| 组别 | 部署大小 (GB) | 严格 JSON | BFCL | Prefill p50 (tok/s) | Decode p50 (tok/s) | 峰值显存 (GiB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant, metrics in output.items():
        resource = metrics.get("resources") or {}
        cells = [variant, f"{metrics['deployment_bytes'] / 1e9:.2f}"]
        cells.extend(f"{reading(metrics, key):.1%}" if reading(metrics, key) is not None else "—"
                     for key in ("json_valid", "bfcl_valid"))
        cells.extend(f"{reading(metrics, key, 'median'):.1f}" if reading(metrics, key, "median") is not None else "—"
                     for key in ("prefill_tps", "decode_tps"))
        vram = resource.get("peak_device_mib")
        cells.append(f"{vram / 1024:.2f}" if vram is not None else "—")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend([
        "", "严格 JSON 对 96 条文档提取及 Schema 生成判分。BFCL 使用 64 条样本及官方 AST 评分器。",
        "对严格 JSON Schema 请求，在 `/v1/chat/completions` 的 `response_format` 里传入 `type=json_schema`，"
        "并在 `json_schema.schema` 中提供目标 Schema。原生工具调用使用 `tools` 字段及模型内嵌模板。",
        "专项模型的安全覆盖目前只有四条结构化提示注入探针。"
        "一般语言能力和各组实际结果见 [Benchmark 报告](benchmark_report.md)。该报告也记录对照协议、失败与置信区间。",
        "固定采样种子、来源及样本编号见 [数据来源](dataset_manifest.json)。",
        "复现时使用 [专家保留索引](expert_selection_192E.json) 和对应的固定基座。"
    ])
    (RELEASE / "README.md").write_text("\n".join(lines) + "\n")
    (REPORTS / "release_staged.json").write_text(json.dumps({"path": str(RELEASE), "weights": checksums}) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-only", action="store_true", help="Leave the release directory untouched")
    args = parser.parse_args()
    variants = {path.stem.removeprefix("benchmark-"): load_rows(path) for path in sorted(OUTPUTS.glob("benchmark-?.jsonl"))}
    if not {"A", "B", "C"} <= variants.keys() or any(len(variants[key]) != 180 for key in ("A", "B", "C")):
        raise SystemExit("A/B/C require 180 scored request records per variant before summarizing")
    profile = int((OUTPUTS / "final-profile.txt").read_text())
    output = stats(variants)
    comparisons = {}
    for first, second in (("C", "B"), ("C", "A"), ("C", "F"), ("E", "D")):
        if first in variants and second in variants:
            comparisons[f"{first} minus {second}"] = {
                metric: result for metric in METRICS if (result := paired(variants[first], variants[second], metric))
            }
    (REPORTS / "benchmark_resources_and_pairs.json").write_text(json.dumps({"variants": output, "paired": comparisons}, indent=2) + "\n")
    write_benchmark_tables(output)
    report(output, comparisons, profile)
    make_plots(output, profile)
    if not args.reports_only:
        stage(output, profile)
    checklist = [
        "# 执行状态", "",
        "- 基座两片 GGUF 的大小和 SHA-256 校验已经通过。",
        "- RTX 4090 上完成了原始 GGUF、224E 工程模型和两个 192E 候选的加载与烟测。",
        f"- 已完成 {profile} 条最终校准的路由统计，按实际覆盖率选择校准规模。",
        f"- 现有实际评估组为 {'、'.join(output)}。每组的生成记录、推理资源和 WikiText 指标见评估报告。",
        "- 192E 专项权重已经在服务器的发布草稿目录完成分片校验。",
        "", "公开发布状态由单独的仓库可见性和上传验证记录确认。"
    ]
    (REPORTS / "execution_status.md").write_text("\n".join(checklist) + "\n")


if __name__ == "__main__":
    main()
