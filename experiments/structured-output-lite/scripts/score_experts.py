"""Aggregate routing statistics and select matched-budget expert subsets."""

import argparse
import json
from pathlib import Path

import numpy as np

WEIGHTS = {"extraction": .40, "tool": .35, "json": .15, "general": .10}
CHANNELS = ("count", "mass", "norm", "weighted_norm")


def normalize(values):
    denominator = values.sum(axis=1, keepdims=True)
    return np.divide(values, denominator, out=np.zeros_like(values), where=denominator > 0)


def collect(report):
    shape = (40, report["expert_count"])
    result = {}
    for domain in WEIGHTS:
        for fold in (0, 1):
            for phase in ("input", "output"):
                label = f"{domain}/{fold}/{phase}"
                group = report["groups"].get(label, [])
                if group and len(group) != shape[0]:
                    raise ValueError(f"Unexpected depth for {label}")
                result[(domain, fold, phase)] = {
                    channel: np.asarray([layer[channel] for layer in group]) if group else np.zeros(shape)
                    for channel in CHANNELS
                }
                if group:
                    counts = result[(domain, fold, phase)]["count"].sum(axis=1)
                    tokens = np.array([layer["tokens"] for layer in group])
                    if not np.array_equal(counts, tokens * report["top_k"]):
                        raise ValueError(f"Lost router events in {label}")
    return result


def score(groups, criterion, output_weight, fold=None):
    phases = ("input", "output")
    combined = {}
    for domain in WEIGHTS:
        streams = {channel: sum(
            values[channel] * (output_weight if phase == "output" else 1)
            for (name, split, phase), values in groups.items()
            if name == domain and phase in phases and (fold is None or fold == split)
        ) for channel in CHANNELS}
        combined[domain] = streams

    def metric(stats):
        if criterion != "reap":
            return stats[criterion]
        count = stats["count"]
        return np.divide(stats["weighted_norm"], count, out=np.zeros_like(count, dtype=float), where=count > 0)

    domains = {domain: normalize(metric(stats).astype(float)) for domain, stats in combined.items()}
    task = sum(WEIGHTS[domain] * values for domain, values in domains.items())
    totals = {channel: sum(stats[channel] for stats in combined.values()) for channel in CHANNELS}
    mixed = normalize(metric(totals).astype(float))
    return mixed, task, domains


def keep_indices(row, width):
    return np.lexsort((np.arange(row.size), -row))[:width]


def selection(scores, experts, top_k, width, method, criterion, output_weight):
    output = {}
    for layer, row in enumerate(scores):
        ids = sorted(keep_indices(row, width))
        output[str(layer)] = [{"source": int(index), "destination": rank, "score": float(row[index])}
                              for rank, index in enumerate(ids)]
    # The pinned GGUF embeds one dormant MTP MoE block. Its tensor width must
    # match the global expert count. Retain a reproducible prefix without a score.
    output[str(len(scores))] = [{"source": index, "destination": index, "score": None}
                                for index in range(width)]
    return {"source_expert_count": experts, "top_k": top_k, "keep_count": width,
            "method": method, "criterion": criterion, "output_weight": output_weight,
            "dormant_mtp_layer": len(scores), "layers": output}


def overlap(left, right, width):
    return [len(set(keep_indices(a, width)) & set(keep_indices(b, width))) / width for a, b in zip(left, right)]


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--criterion", choices=("count", "mass", "reap"), default="mass")
    parser.add_argument("--output-weight", type=float, default=1.0)
    parser.add_argument("--keep", nargs="+", type=int, default=[224, 192])
    args = parser.parse_args()
    if args.output_weight <= 0:
        parser.error("output weight must be positive")
    stats = json.loads(args.profile.read_text())
    groups = collect(stats)
    count = sum(group["count"] for group in groups.values())
    args.outputs.mkdir(parents=True, exist_ok=True)
    args.reports.mkdir(parents=True, exist_ok=True)
    for channel, filename in (("count", "expert_count"), ("mass", "routing_mass"),
                              ("norm", "expert_output_norm"), ("weighted_norm", "reap_scores")):
        results = {"/".join(map(str, key)): arrays[channel] for key, arrays in groups.items()}
        if channel in ("norm", "weighted_norm"):
            results = {
                "/".join(map(str, key)): np.divide(
                    arrays[channel], arrays["count"], out=np.zeros_like(arrays[channel], dtype=float),
                    where=arrays["count"] > 0)
                for key, arrays in groups.items()
            }
        np.savez_compressed(args.outputs / f"{filename}.npz", **results)
    mixed, task, domains = score(groups, args.criterion, args.output_weight)
    np.savez_compressed(args.outputs / "task_scores.npz", mixed=mixed, task=task, **domains)
    first = score(groups, args.criterion, args.output_weight, fold=0)
    second = score(groups, args.criterion, args.output_weight, fold=1)
    tag = args.criterion
    metrics = (count > 0).mean(axis=1).tolist()
    cover = {"samples": len(stats["samples"]), "coverage_per_layer": metrics, "median_coverage": float(np.median(metrics)),
             "min_coverage": min(metrics), "comparison": {}, "domains": {
                 domain: (sum(value["count"] for key, value in groups.items() if key[0] == domain) > 0).mean(axis=1).tolist()
                 for domain in WEIGHTS
             }}
    for width in args.keep:
        if not stats["top_k"] <= width <= stats["expert_count"]:
            parser.error("keep width must be between Top-K and original count")
        cover["comparison"][width] = {
            "mixed_split_half_overlap": overlap(first[0], second[0], width),
            "task_split_half_overlap": overlap(first[1], second[1], width),
            "mixed_vs_task_overlap": overlap(mixed, task, width),
            "criterion_agreement": {
                alternative: overlap(task, score(groups, alternative, args.output_weight)[1], width)
                for alternative in ("count", "mass", "reap")
            },
        }
        for method, scores in (("mixed", mixed), ("task", task)):
            if not np.all(scores.sum(axis=1) > 0):
                raise ValueError("Missing data for one or more profiled layers")
            output = selection(scores, stats["expert_count"], stats["top_k"], width, method, tag, args.output_weight)
            save(args.outputs / f"expert_selection_{method}_{width}E.json", output)
    save(args.reports / "expert_coverage.json", cover)
    print(json.dumps({key: cover[key] for key in ("samples", "median_coverage", "min_coverage")}, indent=2))


if __name__ == "__main__":
    main()
