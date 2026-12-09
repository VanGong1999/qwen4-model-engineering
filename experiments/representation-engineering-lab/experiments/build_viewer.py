"""Export measured metrics for offline file:// use."""
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    datasets = {}
    for name, base in (("cpu", root/"outputs/metrics"),("cuda",root/"outputs/remote/metrics")):
        if (base/"run.json").is_file():
            datasets[name] = {p.stem:json.loads(p.read_text()) for p in sorted(base.glob("*.json"))}
    (root/"visualization/metrics-data.js").write_text(
        "window.LAB_MEASUREMENTS = " + json.dumps(datasets,ensure_ascii=False,separators=(",",":")) + ";\n"
    )


if __name__ == "__main__":
    main()
