"""Run every experiment and write local artifacts with explicit provenance."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

import torch

from src.model import ModelConfig
from experiments import studies


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--previous", type=Path, help="Read-only StructuredOutput-Lite reports directory")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    seed = config.pop("seed")
    cfg = ModelConfig(**config)
    device = torch.device("cpu" if args.device == "cpu" or not torch.cuda.is_available() else "cuda")
    print("Device:", device, "requested:", args.device, "torch:", torch.__version__, "seed:", seed, flush=True)
    if args.device == "cuda" and device.type != "cuda":
        print("CUDA unavailable, falling back to CPU.", flush=True)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    previous = args.previous or Path(__file__).resolve().parents[1] / "configs" / "historical"
    out = args.output
    for directory in ("metrics", "figures", "logs"):
        (out/directory).mkdir(parents=True, exist_ok=True)
    checked = {}
    results = {}
    try:
        with torch.inference_mode():
            model, tokens, results["01"], results["02"] = studies.observe(cfg,device)
            write_json(out/"metrics"/"01.json",results["01"])
            write_json(out/"metrics"/"02.json",results["02"])
            checked.update({"01":"completed","02":"completed"})
            experiments = {
                "03":lambda:studies.direction_study(generator),
                "04":lambda:studies.projection_study(generator),
                "05":lambda:studies.steering_study(model,tokens,generator),
                "06":lambda:studies.weight_study(generator),
                "07":studies.kl_study,
                "08":lambda:studies.search_study(generator),
                "09":lambda:studies.quantization_study(generator,previous),
                "10":lambda:studies.evaluation_study(generator,previous),
            }
            for number, experiment in experiments.items():
                start = time.monotonic()
                result = experiment()
                results[number] = result
                write_json(out/"metrics"/f"{number}.json",result)
                checked[number] = "completed"
                print(f"{number}: computed {', '.join(result)} in {time.monotonic()-start:.3f}s",flush=True)
        tables = {
            "shapes": [{"point": name, "shape": shape} for name, shape in results["01"]["observation_shapes"].items()],
            "activations": [{"point": name, **values} for name, values in results["02"]["activation"].items()],
            "direction": results["03"]["grid"], "projection": results["04"]["checks"],
            "steering": results["05"]["sweep"], "weight_maps": results["06"]["variants"],
            "kl": results["07"]["distribution_sweep"], "trials": results["08"]["trials"],
            "quantization": [{k:v for k,v in row.items() if k != "error_sample"} for row in results["09"]["quantized"]],
            "permissions": results["10"]["mock_permissions"],
            "benign_requests": [{"split": split, **row} for split, entry in results["10"]["simulated_benign_splits"].items()
                                for row in entry["requests"]],
        }
        for name, data in tables.items():
            columns = list(dict.fromkeys(key for row in data for key in row))
            with (out/"metrics"/f"{name}.csv").open("w",newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows({key:json.dumps(value,ensure_ascii=False) if isinstance(value,(dict,list)) else value
                                  for key,value in row.items()} for row in data)
        if not args.no_figures:
            from experiments.figures import render
            render(results,out/"figures")
    finally:
        env = {"seed":seed,"device":str(device),"requested_device":args.device,"torch":str(torch.__version__),
               "python":platform.python_version(),"platform":platform.platform(),"timestamp_utc":datetime.now(timezone.utc).isoformat(),
               "config":config,"completed":checked,
               "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else None}
        write_json(out/"metrics"/"run.json",env)
    print(f"All {len(checked)} experiments recorded in {out}",flush=True)


if __name__ == "__main__":
    main()
