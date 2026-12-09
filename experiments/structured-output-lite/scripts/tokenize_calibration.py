"""Render teacher-forced samples with llama.cpp's embedded model template."""

import argparse
import hashlib
import itertools
import json
import urllib.error
import urllib.request
from pathlib import Path

TEMPLATE = {"chat_template_kwargs": {"enable_thinking": False}}


def request_json(url, endpoint, data=None, timeout=60):
    payload = None if data is None else json.dumps(data, ensure_ascii=False).encode()
    request = urllib.request.Request(url + endpoint, data=payload, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        message = error.read(2048).decode("utf-8", "replace")
        raise RuntimeError(f"{endpoint} returned {error.code} {message}") from error


def render(url, messages, tools, generation):
    data = dict(TEMPLATE, messages=messages, add_generation_prompt=generation)
    if tools:
        data["tools"] = tools
    return request_json(url, "/apply-template", data)["prompt"]


def tokenize(url, text):
    return request_json(url, "/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]


def make_record(url, item, maximum):
    if item["task"] == "general":
        ids = tokenize(url, item["text"])
        split = len(ids)
    else:
        tools = item.get("tools", [])
        messages = item["messages"]
        prefix = tokenize(url, render(url, messages, tools, True))
        ids = tokenize(url, render(url, messages + [item["reference"]], tools, False))
        split = sum(1 for _ in itertools.takewhile(lambda pair: pair[0] == pair[1], zip(prefix, ids)))
        if split < 1 or len(prefix) - split > 16 or split == len(ids):
            raise ValueError(f"{item['id']}: bad teacher-forcing boundary ({split}/{len(prefix)}/{len(ids)})")
    if len(ids) > maximum:
        raise ValueError(f"{item['id']}: {len(ids)} tokens exceeds configured limit {maximum}")
    return {"id": item["id"], "domain": item["domain"], "input_tokens": split, "tokens": ids,
            "fold": int(hashlib.sha256(item["id"].encode()).hexdigest(), 16) % 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8914")
    parser.add_argument("--limit", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=2048)
    args = parser.parse_args()
    results = []
    skipped = []
    for line in args.input.read_text().splitlines()[:args.limit]:
        item = json.loads(line)
        try:
            results.append(make_record(args.url, item, args.max_tokens))
        except (ValueError, RuntimeError) as error:
            skipped.append({"id": item["id"], "reason": str(error)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rejected = args.output.with_suffix(".rejected.json")
    rejected.write_text(json.dumps(skipped, ensure_ascii=False, indent=2) + "\n")
    if skipped:
        raise SystemExit(f"{len(skipped)} invalid or oversized rows. See {rejected}")
    args.output.write_text("".join(json.dumps(record) + "\n" for record in results))
    print(f"Wrote {len(results)} tokenized conversations to {args.output}")


if __name__ == "__main__":
    main()
