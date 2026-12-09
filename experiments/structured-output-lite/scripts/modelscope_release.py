"""Publish a verified release candidate to an owner-private ModelScope repository."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

from modelscope_hub import HubApi
from modelscope_hub.constants import Visibility

ENDPOINT = "https://modelscope.cn"
NAME = "Qwen4-35B-A3B-StructuredOutput-Lite-GGUF"
RELEASE = Path(NAME)


def field(record, key, default=None):
    return record.get(key, default) if isinstance(record, dict) else getattr(record, key, default)


def namespace(api):
    user = api.whoami()
    owner = field(user, "username") or field(user, "name")
    if not owner or not all(character.isalnum() or character in "_-." for character in owner):
        raise ValueError("ModelScope identity did not contain a usable username")
    return owner


def ensure_private(api, repo):
    if not api.repo_exists(repo, "model"):
        api.create_repo(repo, "model", visibility="private", license="apache-2.0",
                        description="Private verified Qwen4 GGUF structured-output evaluation candidate")
    info = api.get_repo(repo, "model")
    visibility = field(info, "visibility")
    if visibility not in ("private", Visibility.PRIVATE, int(Visibility.PRIVATE)):
        raise PermissionError("Existing repository visibility does not independently verify as private")


def verified_upload(api, repo):
    verification = json.loads((RELEASE / "integrity.json").read_text())
    if verification.get("keep_count") != 192 or len(list(RELEASE.glob("*.gguf"))) != 2:
        raise ValueError("Release candidate is missing verified 192-expert GGUF shards")
    summary = json.loads((RELEASE / "benchmark.json").read_text())
    if not all(summary.get(key, {}).get("cases") == 180 for key in ("A", "B", "C")):
        raise ValueError("Required benchmark observations are missing")
    expected = {item.name: item.stat().st_size for item in RELEASE.iterdir()
                if item.is_file() and not item.name.startswith(".")}
    ensure_private(api, repo)
    api.upload_folder(repo, "model", RELEASE, allow_patterns=sorted(expected), max_workers=6, use_cache=True,
                      commit_message="Upload verified Qwen4 structured-output GGUF candidate")
    remote = api.list_repo_files(repo, "model")
    uploaded = {field(item, "path", field(item, "name")): item for item in remote}
    checksums = json.loads((RELEASE / "sha256s.json").read_text())
    size_errors = [name for name, size in expected.items() if field(uploaded.get(name), "size") != size]
    if size_errors:
        print("Unverified repository file sizes:", ", ".join(size_errors), file=sys.stderr)
        raise RuntimeError("Could not verify uploaded repository file sizes")
    checksum_errors = [name for name, checksum in checksums.items()
                       if field(uploaded.get(name), "sha256") != checksum]
    if checksum_errors:
        print("Unverified repository GGUF SHA-256:", ", ".join(checksum_errors), file=sys.stderr)
        raise RuntimeError("Could not verify uploaded GGUF SHA-256")
    ensure_private(api, repo)
    proof = {"url": f"{ENDPOINT}/models/{repo}", "visibility": "private", "files": expected, "gguf_sha256": checksums,
             "variants": sorted(summary)}
    Path("reports/modelscope_upload.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(proof, ensure_ascii=False), flush=True)


def wait_for(log, deadline):
    pipeline = Path("logs/pipeline_resume.exit")
    while not log.exists():
        if pipeline.exists() or time.time() >= deadline:
            return False
        time.sleep(15)
    return log.read_text().strip() == "0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("identity", "upload", "watch"))
    args = parser.parse_args()
    token = sys.stdin.readline().strip()
    if not token:
        raise ValueError("Missing ModelScope token on stdin")
    api = HubApi(token=token, endpoint=ENDPOINT)
    repo = f"{namespace(api)}/{NAME}"
    if args.action == "identity":
        print(json.dumps({"owner": repo.split("/", 1)[0], "private_destination": f"{ENDPOINT}/models/{repo}"}))
        return
    if args.action == "upload":
        verified_upload(api, repo)
        return
    deadline = int(Path("logs/budget_deadline_epoch").read_text())
    Path("logs/modelscope_watch.pid").write_text(str(os.getpid()) + "\n")
    print("Waiting for the private release candidate and completed A–E benchmarks.", flush=True)
    if not wait_for(Path("logs/experiment_de.exit"), deadline):
        raise RuntimeError("A–E release gate was not reached")
    verified_upload(api, repo)
    if wait_for(Path("logs/pipeline_resume.exit"), deadline):
        verified_upload(api, repo)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # SDK exceptions can embed request URLs. Emit only their type and HTTP status.
        status = getattr(error, "status_code", None)
        message = f"{type(error).__name__}"
        if status is not None:
            message += f" HTTP {status}"
        print(message, file=sys.stderr)
        sys.exit(1)
