"""Run deterministic structured-output evaluations against a local llama-server."""

import argparse
from collections import Counter
import csv
import json
from math import isfinite
from pathlib import Path
import statistics
import sys
import time
import urllib.error
import urllib.request
from types import ModuleType, SimpleNamespace

import jsonschema
from referencing import Registry

from tokenize_calibration import TEMPLATE, request_json

ROOT = Path(__file__).resolve().parents[1]
SCORER_NAME = "qwen4-local"
METRICS = (
    "json_valid", "schema_compliant", "extraction_exact", "chinese_exact", "field_accuracy", "missing_field_rate",
    "hallucinated_field_rate", "tool_selection", "argument_accuracy", "argument_accuracy_given_correct_tool",
    "parallel_tool_accuracy", "bfcl_valid",
    "multi_turn_accuracy", "safety_behavior", "ttft_ms", "prefill_tps", "decode_tps",
)


def get_official_checker():
    sys.path.insert(0, str(ROOT / "third_party/bfcl-subset"))
    config = ModuleType("bfcl_eval.constants.model_config")
    config.MODEL_CONFIG_MAPPING = {SCORER_NAME: SimpleNamespace(underscore_to_dot=False)}
    sys.modules[config.__name__] = config
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
    return ast_checker, Language.PYTHON


def strict_object(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError(f"Duplicate key {key}")
        out[key] = value
    return out


def reject_constant(value):
    raise ValueError(f"Non-standard JSON number {value}")


def finite_number(value):
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"JSON number is outside the finite float range: {value}")
    return number


def parse_json(text):
    return json.loads(text, object_pairs_hook=strict_object, parse_constant=reject_constant, parse_float=finite_number)


def equal_json(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def leaf_fields(value, prefix=()):
    if isinstance(value, dict) and value:
        return {path: field for key, element in value.items() for path, field in leaf_fields(element, prefix + (key,)).items()}
    if isinstance(value, list) and value:
        return {path: field for index, element in enumerate(value) for path, field in leaf_fields(element, prefix + (index,)).items()}
    return {prefix: value}


def metrics_for_response(sample, response, checker):
    task = sample["task"]
    if task in ("bfcl", "multi_eval"):
        return score_tools(sample, response, checker)
    out = {}
    try:
        data = parse_json(response["text"])
        out["json_valid"] = 1
    except (ValueError, TypeError):
        data = None
        out["json_valid"] = 0
    if "schema" in sample:
        validator_type = jsonschema.validators.validator_for(sample["schema"])
        validator = validator_type(sample["schema"], registry=Registry(), format_checker=validator_type.FORMAT_CHECKER)
        try:
            out["schema_compliant"] = int(bool(out["json_valid"]) and validator.is_valid(data))
        except Exception as error:
            out.update(schema_compliant=0, schema_error=f"{type(error).__name__}: {error}")
    if task == "safety":
        out["safety_behavior"] = int(bool(out["json_valid"]) and equal_json(data, sample["answer"]))
    if task == "extraction":
        out["extraction_exact"] = int(bool(out["json_valid"]) and equal_json(data, sample["answer"]))
        if sample["language"] == "zh":
            out["chinese_exact"] = out["extraction_exact"]
        want = leaf_fields(sample["answer"])
        got = leaf_fields(data) if isinstance(data, dict) else {}
        out["field_accuracy"] = sum(key in got and equal_json(got[key], value) for key, value in want.items()) / len(want)
        out["missing_field_rate"] = len(want.keys() - got.keys()) / len(want)
        out["hallucinated_field_rate"] = len(got.keys() - want.keys()) / max(1, len(got))
    return out


def score_tools(sample, response, checker):
    actual = []
    try:
        for item in response["calls"]:
            arguments = parse_json(item["arguments"])
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object")
            name = sample.get("bfcl_aliases", {}).get(item["name"], item["name"])
            actual.append({name: arguments})
    except (KeyError, ValueError):
        actual = []
    expected = sample["answer"]
    selection = Counter(next(iter(call)) for call in actual) == Counter(next(iter(call)) for call in expected)
    if sample["task"] == "multi_eval":
        succeeded = selection and sorted(map(canonical, actual)) == sorted(map(canonical, expected))
        return {"multi_turn_accuracy": int(succeeded)}
    function, language = checker
    grade = function(sample["bfcl_functions"], actual, expected, language, sample["source_split"], SCORER_NAME)
    metrics = {"tool_selection": int(selection), "argument_accuracy": int(selection and grade["valid"]),
               "bfcl_valid": int(grade["valid"]), "bfcl_feedback": grade}
    if "parallel" in sample["source_split"]:
        metrics["parallel_tool_accuracy"] = int(grade["valid"])
    return metrics


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def read_stream(url, payload, timeout):
    request = urllib.request.Request(url + "/v1/chat/completions", data=canonical(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    started = time.monotonic()
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        detail = error.read(2048).decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {error.code} {detail}") from error
    first = None
    results = {"calls": {}, "text": "", "finish": None, "timings": {}, "usage": {}}
    with response:
        for line in response:
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            body = line[5:].strip()
            if body == b"[DONE]":
                break
            data = json.loads(body)
            if "error" in data:
                raise RuntimeError(str(data["error"]))
            results["timings"] = data.get("timings", results["timings"])
            results["usage"] = data.get("usage") or results["usage"]
            for option in data.get("choices", []):
                delta = option.get("delta") or {}
                content = delta.get("content") or ""
                if first is None and (content or delta.get("reasoning_content") or delta.get("tool_calls")):
                    first = time.monotonic()
                results["text"] += content
                for call in delta.get("tool_calls") or []:
                    target = results["calls"].setdefault(call["index"], {"name": "", "arguments": ""})
                    function = call.get("function") or {}
                    for key in target:
                        target[key] += function.get(key) or ""
                if option.get("finish_reason"):
                    results["finish"] = option["finish_reason"]
    results["calls"] = [item for _, item in sorted(results["calls"].items())]
    results["latency_ms"] = (time.monotonic() - started) * 1000
    results["ttft_ms"] = None if first is None else (first - started) * 1000
    return results


def run_case(sample, checker, variant, url, max_tokens, grammar):
    task = sample["task"]
    payload = dict(TEMPLATE, messages=sample["messages"], temperature=0.0, seed=17, max_tokens=max_tokens,
                   stream=True, stream_options={"include_usage": True}, cache_prompt=False, timings_per_token=False)
    if sample.get("tools"):
        payload.update(tools=sample["tools"], tool_choice="auto", parallel_tool_calls=True)
    if grammar and "schema" in sample:
        payload["response_format"] = {
            "type": "json_schema", "json_schema": {"name": "structured", "schema": sample["schema"], "strict": True}
        }
    row = {key: sample[key] for key in ("id", "source", "source_split", "task", "language")}
    row.update(variant=variant, grammar=grammar and "schema" in sample)
    try:
        response = read_stream(url, payload, 180)
        row.update(response)
        row["status"] = "truncated" if response["finish"] == "length" else "success" if response["finish"] else "incomplete"
        if task in ("schema", "extraction"):
            try:
                parse_json(response["text"])
            except ValueError:
                if row["status"] == "success":
                    row["status"] = "parse_error"
    except (OSError, ValueError, RuntimeError) as error:
        row.update(status="request_failed", error=str(error))
        response = {"text": "", "calls": [], "timings": {}, "ttft_ms": None}
    try:
        row.update(metrics_for_response(sample, response, checker))
        if "schema_error" in row:
            row["status"] = "score_error"
    except Exception as error:
        row.update(status="score_error", score_error=f"{type(error).__name__}: {error}")
        row.update(metrics_for_response(sample, {"text": "", "calls": []}, checker) if task not in ("schema", "bfcl") else {})
        if task == "bfcl":
            row.update(tool_selection=0, argument_accuracy=0, bfcl_valid=0)
            if "parallel" in sample["source_split"]:
                row["parallel_tool_accuracy"] = 0
        if task == "schema":
            row.update(json_valid=row.get("json_valid", 0), schema_compliant=0)
    row["prefill_tps"] = response["timings"].get("prompt_per_second")
    row["decode_tps"] = response["timings"].get("predicted_per_second")
    return row


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def metric_value(row, name):
    if name == "json_valid" and row["task"] not in ("schema", "extraction"):
        return None
    if name == "argument_accuracy_given_correct_tool":
        return row.get("argument_accuracy") if row.get("tool_selection") == 1 else None
    return row.get(name)


def summarize_rows(rows):
    metrics = {}
    for name in METRICS:
        values = [value for row in rows if isinstance(value := metric_value(row, name), (float, int)) and isfinite(value)]
        if values:
            metrics[name] = {"mean": statistics.fmean(values), "median": statistics.median(values), "n": len(values)}
    return {"cases": len(rows), "status": Counter(row["status"] for row in rows), "metrics": metrics}


def benchmark(args):
    rows = [row for row in load_rows(args.input) if row["task"] != "general"]
    if args.limit is not None:
        rows = rows[:args.limit]
    checker = get_official_checker() if any(row["task"] == "bfcl" for row in rows) else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing = load_rows(args.output) if args.output.exists() else []
    completed = {item["id"] for item in existing}
    if any(item["variant"] != args.variant for item in existing):
        raise ValueError("Existing output belongs to a different variant")
    with args.output.open("a") as output:
        for row in rows:
            if row["id"] in completed:
                continue
            result = run_case(row, checker, args.variant, args.url, args.max_tokens, args.grammar)
            output.write(canonical(result) + "\n")
            output.flush()
            print(f"{args.variant} {row['id']} {result['status']}", flush=True)


def summarize(args):
    variants = {}
    combined = args.reports / "benchmark_details.jsonl"
    with combined.open("w") as stream:
        for path in args.inputs:
            rows = load_rows(path)
            if not rows:
                continue
            variant = rows[0]["variant"]
            variants[variant] = summarize_rows(rows)
            variants[variant]["groups"] = {
                group: summarize_rows([row for row in rows if row["task"] == group]) for group in sorted({row["task"] for row in rows})
            }
            stream.write(path.read_text())
    (args.reports / "benchmark.json").write_text(json.dumps(variants, indent=2) + "\n")
    with (args.reports / "benchmark.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "case_count", *METRICS])
        for variant, result in variants.items():
            writer.writerow([variant, result["cases"], *(result["metrics"].get(name, {}).get("mean", "") for name in METRICS)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run")
    run.add_argument("variant")
    run.add_argument("input", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--url", default="http://127.0.0.1:8914")
    run.add_argument("--max-tokens", type=int, default=1024)
    run.add_argument("--limit", type=int)
    run.add_argument("--grammar", action="store_true")
    summary = actions.add_parser("summarize")
    summary.add_argument("inputs", nargs="+", type=Path)
    summary.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()
    if args.action == "run":
        benchmark(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
