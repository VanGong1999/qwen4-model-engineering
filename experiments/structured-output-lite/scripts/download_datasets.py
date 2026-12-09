"""Fetch the pinned public source files needed for the first experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

FILES = {
    "LiquidAI/structured-extraction": ["train.parquet", "test.parquet", "test_unseen.parquet"],
    "NousResearch/hermes-function-calling-v1": [
        "func-calling-singleturn.json", "func-calling.json", "json-mode-singleturn.json", "json-mode-agentic.json"
    ],
    "Salesforce/wikitext": [
        "wikitext-2-raw-v1/train-00000-of-00001.parquet", "wikitext-2-raw-v1/test-00000-of-00001.parquet"
    ],
    "epfl-dlab/JSONSchemaBench": ["Github_easy/test-00000-of-00001.parquet",
                                  "Github_medium/test-00000-of-00001.parquet"],
}


def inventories(reports):
    for repo, names in FILES.items():
        label = repo.replace("/", "_")
        ref = json.loads((reports / f"hf-dataset-{label}.json").read_text())
        if ref["gated"]:
            raise ValueError(f"{repo}: gated")
        reference = {row["rfilename"]: row for row in ref["siblings"]}
        model_scope_path = reports / f"ms-dataset-{label}.json"
        mirror = {}
        if model_scope_path.exists():
            data = json.loads(model_scope_path.read_text())
            mirror = {row["Path"]: row for row in data["Data"]["Files"]}
        for name in names:
            file = reference[name]
            sha = file.get("lfs", {}).get("sha256")
            blob = file["blobId"]
            size = reference[name]["size"]
            sources = []
            ms = mirror.get(name, {})
            if ms.get("Sha256") == sha and ms.get("Size") == size:
                sources.append(f"https://modelscope.cn/datasets/{repo}/resolve/{ms['Revision']}/{name}")
            sources.extend(f"https://{host}/datasets/{repo}/resolve/{ref['sha']}/{name}"
                           for host in ("hf-mirror.com", "huggingface.co"))
            yield dict(repo=repo, revision=ref["sha"], file=name, sha256=sha, git_blob_sha1=blob, size=size,
                       license=ref["cardData"]["license"], candidates=sources)


def fetch(entry, raw):
    path = raw / entry["repo"] / entry["file"]
    path.parent.mkdir(parents=True, exist_ok=True)

    def matches(file):
        if not file.exists() or file.stat().st_size != entry["size"]:
            return False
        with file.open("rb") as stream:
            if entry["sha256"]:
                return hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]
            checksum = hashlib.sha1(f"blob {entry['size']}\0".encode())
            return hashlib.file_digest(stream, lambda: checksum).hexdigest() == entry["git_blob_sha1"]

    if matches(path):
        return dict(entry, source="local cache")
    temp = path.with_name(path.name + ".part")
    for url in entry["candidates"]:
        command = ["curl", "-fLsS", "--connect-timeout", "7", "--max-time", "90",
                   "--retry", "1", "-o", str(temp), url]
        if subprocess.run(command, check=False).returncode == 0 and matches(temp):
            temp.replace(path)
            print(f"{entry['file']} {entry['size']} bytes verified", flush=True)
            return dict(entry, source=url)
    raise RuntimeError(f"No verified download for {entry['repo']}/{entry['file']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        report = list(pool.map(lambda entry: fetch(entry, args.raw), inventories(args.reports)))
    (args.reports / "dataset_downloads.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
