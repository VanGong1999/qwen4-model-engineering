"""Resume committed GGUF prefixes and fetch disjoint, revision-pinned HTTP ranges."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

BLOCK = 64 * 1024 ** 2
RESERVE = 15 * 1024 ** 3
HEADERS = re.compile(rb"^content-range:\s*bytes (\d+)-(\d+)/(\d+)\s*$", re.I | re.M)
REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QUANT = "UD-Q4_K_XL"


def manifest():
    hf = json.loads(Path("reports/hfm-unsloth_Qwen4-35B-A3B-GGUF.json").read_text())
    ms = json.loads(Path("reports/ms-unsloth_Qwen4-35B-A3B-GGUF.json").read_text())
    mirrors = {row["Path"]: row for row in ms["Data"]["Files"]}
    for row in sorted(hf["siblings"], key=lambda item: item["rfilename"]):
        name = row["rfilename"]
        if not name.startswith(QUANT + "/") or not name.endswith("-of-00002.gguf"):
            continue
        meta = mirrors[name]
        expected = row["lfs"]["sha256"]
        if meta["Sha256"] != expected or meta["Size"] != row["size"]:
            raise ValueError("Mirror file differs from the fixed official revision")
        yield {
            "path": Path("models/base") / name, "size": row["size"], "sha256": expected,
            "urls": [f"https://modelscope.cn/models/{REPO}/resolve/{meta['Revision']}/{name}",
                     f"https://hf-mirror.com/{REPO}/resolve/{hf['sha']}/{name}"],
        }


def verify(file, row):
    if file.stat().st_size != row["size"]:
        return False
    with file.open("rb") as data:
        if data.read(4) != b"GGUF":
            return False
        data.seek(0)
        return hashlib.file_digest(data, "sha256").hexdigest() == row["sha256"]


def save_state(path, state):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as file:
        json.dump(state, file)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(path)


def fetch(row, start, end, scratch):
    path = row["path"]
    low, high = start, end - 1
    header = scratch / f"{path.stem}.{start}.headers"
    chunk = scratch / f"{path.stem}.{start}.chunk"
    for url in row["urls"]:
        for retry in range(3):
            command = ["curl", "-fLsS", "--connect-timeout", "8", "--max-time", "180", "--speed-time", "40",
                       "--speed-limit", "131072", "--max-filesize", str(end - start),
                       "--range", f"{low}-{high}", "--dump-header", str(header), "--output", str(chunk), url]
            result = subprocess.run(command, capture_output=True, text=True)
            if result.returncode != 0 or not header.exists() or chunk.stat().st_size != end - start:
                continue
            ranges = HEADERS.findall(header.read_bytes())
            if ranges and tuple(map(int, ranges[-1])) == (low, high, row["size"]):
                return chunk, header
    raise RuntimeError(f"{path.name}: no valid HTTP range for bytes {low}..{high}")


def copy_chunk(chunk, target, offset):
    with chunk.open("rb") as stream, target.open("r+b", buffering=0) as destination:
        destination.seek(offset)
        while data := stream.read(8 * 1024 ** 2):
            if destination.write(data) != len(data):
                raise OSError("Short GGUF write")
        os.fsync(destination.fileno())


def download(rows, workers, pause_file=None):
    pending = []
    remaining = 0
    for row in rows:
        path = row["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if not verify(path, row):
                raise ValueError(f"Invalid existing GGUF {path}")
            continue
        part = path.with_suffix(".gguf.part")
        part.touch(exist_ok=True)
        state_path = path.with_suffix(".gguf.ranges.json")
        state = (json.loads(state_path.read_text()) if state_path.exists()
                 else {"prefix": part.stat().st_size, "completed": [], "sha256": row["sha256"]})
        if state["sha256"] != row["sha256"] or not 0 <= state["prefix"] <= row["size"]:
            raise ValueError(f"Invalid resume journal for {path}")
        completed = set(state["completed"])
        known = set(range(state["prefix"], row["size"], BLOCK))
        if not completed <= known:
            raise ValueError(f"Invalid range offsets for {path}")
        row.update(part=part, state_path=state_path, state=state)
        for start in sorted(known - completed):
            end = min(start + BLOCK, row["size"])
            remaining += end - start
            pending.append((start - state["prefix"], row, start, end))
        save_state(state_path, state)
    root = rows[0]["path"].parent
    if shutil.disk_usage(root).free < remaining + workers * BLOCK + RESERVE:
        raise OSError("Parallel download would violate the disk reserve")
    queue = iter(sorted(pending, key=lambda item: item[0]))

    with tempfile.TemporaryDirectory(prefix=".ranges-", dir=root) as work, ThreadPoolExecutor(max_workers=workers) as pool:
        directory = Path(work)
        running = {}

        def schedule():
            if pause_file is not None and pause_file.exists():
                return
            task = next(queue, None)
            if task is not None:
                _, row, start, end = task
                running[pool.submit(fetch, row, start, end, directory)] = task

        for worker in range(workers):
            schedule()
        while running:
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for job in finished:
                _, row, start, end = running.pop(job)
                chunk, header = job.result()
                copy_chunk(chunk, row["part"], start)
                row["state"]["completed"].append(start)
                save_state(row["state_path"], row["state"])
                chunk.unlink()
                header.unlink()
                print(f"{row['path'].name} committed bytes {start}..{end - 1}", flush=True)
                schedule()
    for row in rows:
        if "part" not in row:
            continue
        expected_ranges = range(row["state"]["prefix"], row["size"], BLOCK)
        if len(row["state"]["completed"]) != len(expected_ranges):
            return False
        if not verify(row["part"], row):
            raise ValueError(f"Final GGUF size, header or SHA-256 failure for {row['path']}")
        row["part"].replace(row["path"])
        print(f"{row['path']} SHA-256 verified", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6, choices=range(2, 9))
    args = parser.parse_args()
    shards = list(manifest())
    if len(shards) != 2:
        raise ValueError("Expected two pinned GGUF shards")
    with Path("logs/download_parallel.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        download(shards, args.workers)


if __name__ == "__main__":
    main()
