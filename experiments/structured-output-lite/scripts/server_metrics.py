"""Sample process RSS and device memory during one llama-server trial."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import time


def vram():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=5, text=True
    )
    return int(output.strip().splitlines()[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("baseline_mib", type=int)
    args = parser.parse_args()
    status = Path(f"/proc/{args.pid}/status")
    peak_rss = 0
    peak_vram = 0
    samples = 0
    while status.exists():
        try:
            contents = status.read_text()
        except FileNotFoundError:
            break
        match = re.search(r"^VmHWM:\s+(\d+) kB", contents, re.M)
        if match:
            peak_rss = max(peak_rss, int(match[1]))
        peak_vram = max(peak_vram, vram())
        samples += 1
        time.sleep(.35)
    args.output.write_text(json.dumps({
        "pid": args.pid, "samples": samples, "peak_process_rss_bytes": peak_rss * 1024,
        "baseline_gpu_mib": args.baseline_mib, "peak_device_mib": peak_vram,
        "peak_device_delta_mib": max(0, peak_vram - args.baseline_mib),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
