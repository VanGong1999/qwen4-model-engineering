"""Select and verify the measured-size-matched lower-bit control."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from urllib.parse import quote

from download_parallel import download

BASE = Path("models/base/UD-Q4_K_XL")
REPO = "unsloth/Qwen4-35B-A3B-GGUF"


def valid(path, file):
    if not path.exists() or path.stat().st_size != file["size"]:
        return False
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            return False
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest() == file["lfs"]["sha256"]


def plan_fetch(file, metadata, revision, dest):
    file_name = quote(file["rfilename"])
    urls = []
    if metadata and (metadata["Sha256"], metadata["Size"]) == (file["lfs"]["sha256"], file["size"]):
        urls.append(f"https://modelscope.cn/models/{REPO}/resolve/{metadata['Revision']}/{file_name}")
    urls.append(f"https://hf-mirror.com/{REPO}/resolve/{revision}/{file_name}")
    return {"path": dest, "size": file["size"], "sha256": file["lfs"]["sha256"], "urls": urls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--pause-file", type=Path)
    args = parser.parse_args()
    reports = Path("reports")
    if args.prefetch:
        sizes = json.loads((reports / "model_size_breakdown.json").read_text())
        target = sizes["file_bytes"] - sizes["tensor_bytes"]["routed"] // 4
    else:
        candidate = next(Path("models/pruned/task-192").glob("*00001-of-00002.gguf"))
        target = sum(path.stat().st_size for path in candidate.parent.glob("*.gguf"))
    hf = json.loads((reports / "hfm-unsloth_Qwen4-35B-A3B-GGUF.json").read_text())
    ms = json.loads((reports / "ms-unsloth_Qwen4-35B-A3B-GGUF.json").read_text())
    mirror = {item["Path"]: item for item in ms["Data"]["Files"]}
    base_hash = next(item["lfs"]["sha256"] for item in hf["siblings"]
                     if item["rfilename"].startswith("UD-Q4_K_XL/") and item["rfilename"].endswith("00002-of-00002.gguf"))
    files = {}
    for item in hf["siblings"]:
        name = item["rfilename"]
        if name.startswith(("UD-IQ", "UD-Q2", "UD-Q3", "UD-Q4_K_S")) and name.endswith("-of-00002.gguf"):
            files.setdefault(name.split("/")[0], []).append(item)
    matches = []
    for name, entries in files.items():
        entries.sort(key=lambda item: item["rfilename"])
        if len(entries) == 2 and entries[1]["lfs"]["sha256"] == base_hash:
            matches.append((abs(sum(item["size"] for item in entries) - target), name, entries))
    delta, quant, (main_file, ple_file) = min(matches)
    folder = Path("models/low_bit") / quant
    folder.mkdir(parents=True, exist_ok=True)
    main = folder / Path(main_file["rfilename"]).name
    ple = folder / Path(ple_file["rfilename"]).name
    local_ple = next(BASE.glob("*00002-of-00002.gguf"))
    if not ple.exists():
        ple.hardlink_to(local_ple)
    elif not ple.samefile(local_ple):
        raise FileExistsError("Lower-bit PLE shard exists with an unexpected inode")
    plan = {"variant": quant, "target_bytes": target, "control_bytes": main_file["size"] + ple_file["size"],
            "absolute_delta_bytes": delta, "model_revision": hf["sha"], "files": [main_file, ple_file],
            "first_shard": str(main)}
    (reports / "low_bit_control.json").write_text(json.dumps(plan, indent=2) + "\n")
    with Path("logs/download_low_bit.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready = download([plan_fetch(main_file, mirror.get(main_file["rfilename"]), hf["sha"], main)],
                         workers=6, pause_file=args.pause_file)
    if not ready:
        print("Low-bit prefetch paused after saving committed ranges")
        return
    if not valid(ple, ple_file):
        raise ValueError("Shared PLE shard fails verification")
    (reports / "low_bit_verified.txt").write_text(str(main) + "\n")
    print(main)


if __name__ == "__main__":
    main()
