"""Read committed model bytes and append one resumable progress measurement."""

import datetime
import json
from pathlib import Path

from download_parallel import BLOCK, manifest


def main():
    instant = datetime.datetime.now(datetime.timezone.utc)
    start = datetime.datetime.fromisoformat(Path("logs/download_parallel.started").read_text().strip())
    total = 0
    committed = 0
    original_prefix = 0
    for row in manifest():
        file = row["path"]
        total += row["size"]
        state_path = file.with_suffix(".gguf.ranges.json")
        if not state_path.exists():
            if file.exists():
                committed += file.stat().st_size
            continue
        state = json.loads(state_path.read_text())
        original_prefix += state["prefix"]
        committed += state["prefix"] + sum(min(BLOCK, row["size"] - start) for start in state["completed"])
    elapsed = (instant - start).total_seconds()
    rate = (committed - original_prefix) / max(1, elapsed)
    line = {"timestamp_utc": instant.isoformat(), "committed_bytes": committed, "total_bytes": total,
            "resume_prefix_bytes": original_prefix, "average_commit_rate_bps": rate,
            "estimated_remaining_seconds": (total - committed) / rate if rate > 0 else None}
    with Path("logs/download_progress.jsonl").open("a") as stream:
        stream.write(json.dumps(line) + "\n")
    print(json.dumps(line))


if __name__ == "__main__":
    main()
