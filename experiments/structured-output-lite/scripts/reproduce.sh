#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT/third_party/llama.cpp-pinned/gguf-py:$PROJECT_ROOT/third_party/moep/src"
server=third_party/llama.cpp-pinned/build/bin/llama-server
base=models/base/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
port=8914
url=http://127.0.0.1:$port
ctx=2048
cpu_moe=${QWEN_CPU_MOE:-6}
server_pid=
monitor_pid=
prefetch_pid=
prefetch_pause=logs/low_bit_pause
mkdir -p logs reports outputs data/tokenized
options=(--ctx-size "$ctx" --batch-size "$ctx" --ubatch-size 128 --n-gpu-layers 99
         --n-cpu-moe "$cpu_moe" --threads 10 --threads-batch 12)
server_options=(--host 127.0.0.1 --port "$port" --parallel 1 --jinja --reasoning off
                --no-webui --spec-type none --no-cache-prompt --no-prefill-assistant)

stop_server() {
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
        server_pid=
    fi
    if [[ -n "$monitor_pid" ]]; then
        wait "$monitor_pid" || true
        monitor_pid=
    fi
}
pause_prefetch() {
    if [[ -n "$prefetch_pid" ]]; then
        touch "$prefetch_pause"
        wait "$prefetch_pid" || true
        prefetch_pid=
    fi
}

cleanup() {
    stop_server
    pause_prefetch
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_server() {
    local variant=$1 model=$2 baseline
    baseline=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    "$server" -m "$model" "${options[@]}" "${server_options[@]}" >"logs/server-$variant.log" 2>&1 &
    server_pid=$!
    python scripts/server_metrics.py "$server_pid" "reports/resources-$variant.json" "$baseline" >"logs/resources-$variant.log" 2>&1 &
    monitor_pid=$!
    for attempt in {1..180}; do
        if curl -fsS --max-time 1 -o /dev/null "$url/health" 2>/dev/null; then
            return
        fi
        if ! kill -0 "$server_pid" 2>/dev/null; then
            tail -n 40 "logs/server-$variant.log"
            return 1
        fi
        sleep 1
    done
    echo "Timed out loading $variant" >&2
    return 1
}

smoke() {
    local variant=$1
    python scripts/run_benchmark.py run "$variant" data/evaluation/smoke.jsonl "outputs/$variant.jsonl" --url "$url" --max-tokens 256
    python - "$variant" <<'PY'
import json, sys
from pathlib import Path
rows = [json.loads(line) for line in (Path("outputs") / f"{sys.argv[1]}.jsonl").read_text().splitlines()]
by_id = {row["id"]: row for row in rows}
if len(rows) != 4 or any(row["status"] != "success" for row in rows):
    raise SystemExit("Smoke generation failed")
if len(by_id["smoke-text"].get("text", "").strip()) < 5:
    raise SystemExit("Smoke text generation returned no usable content")
if not by_id["smoke-json"].get("schema_compliant") or not by_id["smoke-zh"].get("extraction_exact"):
    raise SystemExit("Smoke JSON or Chinese extraction failed")
if not by_id["smoke-tool"].get("multi_turn_accuracy"):
    raise SystemExit("Smoke tool call failed")
PY
}

variant() {
    local name=$1 model=$2
    shift 2
    start_server "$name" "$model"
    python scripts/run_benchmark.py run "$name" data/evaluation/evaluation.jsonl "outputs/benchmark-$name.jsonl" --url "$url" "$@"
    python scripts/run_benchmark.py run "$name" data/supplemental/supplemental.jsonl "outputs/benchmark-$name.jsonl" --url "$url" "$@"
    stop_server
    tools/bin/perplexity_subset -m "$model" "${options[@]}" -f data/tokenized/general.jsonl \
        -o "reports/perplexity-$name.jsonl" >"logs/perplexity-$name.log" 2>&1
}

score_n() {
    local count=$1
    head -n "$count" data/tokenized/calibration.jsonl > "data/tokenized/calibration-$count.jsonl"
    if [[ ! -s "outputs/profile-$count.json" ]]; then
        tools/bin/profile_experts -m "$base" "${options[@]}" -f "data/tokenized/calibration-$count.jsonl" \
            -o "outputs/profile-$count.tmp" >"logs/profile-$count.log" 2>&1
        mv "outputs/profile-$count.tmp" "outputs/profile-$count.json"
    fi
    python scripts/score_experts.py "outputs/profile-$count.json" --outputs "outputs/profile-$count" --reports "reports/profile-$count"
}

candidate() {
    local method=$1 count=$2 profile=$3 directory model
    directory=models/pruned/$method-$count
    model="$directory/${base##*/}"
    if [[ ! -f "$directory/integrity.json" ]]; then
        python scripts/model_surgery.py prune "$base" "$directory" \
            --selection "outputs/profile-$profile/expert_selection_${method}_${count}E.json" --charge-shared
    fi
    printf '%s\n' "$model"
}

compare_abc() {
    local profile=$1 mixed task
    mixed=$(candidate mixed 192 "$profile" | tail -n 1)
    task=$(candidate task 192 "$profile" | tail -n 1)
    start_server B-smoke "$mixed"
    smoke B-smoke
    stop_server
    start_server C-smoke "$task"
    smoke C-smoke
    stop_server
    pause_prefetch
    variant A "$base"
    variant B "$mixed"
    variant C "$task"
    python scripts/run_benchmark.py summarize outputs/benchmark-{A,B,C}.jsonl
    python scripts/summarize_experiment.py
}

step=${1:-abc}
df -h "$QWEN_DATA_ROOT"
case "$step" in
    abc|pilot)
        test "$(cat "logs/${QWEN_DOWNLOAD_JOB:-download_base}.exit")" = 0
        test "$(cat logs/build_llama_archive.exit)" = 0
        python scripts/model_surgery.py inspect "$base" reports
        python scripts/report_profile.py
        bash scripts/build_native_tools.sh
        if [[ ! -s data/tokenized/calibration.jsonl || ! -s data/tokenized/general.jsonl || ! -s data/tokenized/expanded.jsonl ]]; then
        start_server A-smoke "$base"
        smoke A-smoke
        python scripts/tokenize_calibration.py data/calibration/calibration.jsonl data/tokenized/calibration.jsonl --url "$url" --limit 128
        python - "$url" <<'PY'
import json, sys
from pathlib import Path
from scripts.tokenize_calibration import make_record
path = Path("data/evaluation/evaluation.jsonl")
rows = [json.loads(line) for line in path.read_text().splitlines()]
out = [make_record(sys.argv[1], row, 2048) for row in rows if row["task"] == "general"]
assert len(out) == 16
Path("data/tokenized/general.jsonl").write_text("".join(json.dumps(row) + "\n" for row in out))
PY
        if [[ -f data/expanded/expanded.jsonl ]]; then
            python scripts/tokenize_calibration.py data/expanded/expanded.jsonl data/tokenized/expanded.jsonl --url "$url" --limit 512
        fi
        stop_server
        fi
        if [[ "$step" == abc && ! -f "$prefetch_pause" ]]; then
            bash scripts/run_logged.sh prefetch_low_bit python scripts/download_low_bit.py --prefetch \
                --pause-file "$prefetch_pause" >logs/prefetch_low_bit.log 2>&1 &
            prefetch_pid=$!
        fi
        for count in 16 64 128; do
            score_n "$count"
        done
        profile=128
        if python - <<'PY'
import json
from pathlib import Path
coverage = json.loads(Path("reports/profile-128/expert_coverage.json").read_text())
raise SystemExit(0 if coverage["median_coverage"] < .95 or coverage["min_coverage"] < .85 else 1)
PY
        then
            if [[ ! -s data/tokenized/expanded.jsonl ]]; then
                echo "Calibration coverage requires more data" >&2
                exit 1
            fi
            cp data/tokenized/expanded.jsonl data/tokenized/calibration.jsonl
            profile=512
            score_n "$profile"
        fi
        printf '%s\n' "$profile" > outputs/final-profile.txt
        python scripts/report_profile.py --profile "$profile"
        pilot=$(candidate mixed 224 "$profile" | tail -n 1)
        start_server smoke224 "$pilot"
        smoke smoke224
        stop_server
        if [[ "$step" == abc ]]; then
            compare_abc "$profile"
        fi
        ;;
    after-profile)
        test "$(cat "logs/${QWEN_DOWNLOAD_JOB:-download_base}.exit")" = 0
        if [[ ! -s reports/candidates/mixed-224/integrity.json ]]; then
            test -s models/pruned/mixed-224/integrity.json
        fi
        test -s outputs/smoke224.jsonl
        compare_abc "$(cat outputs/final-profile.txt)"
        ;;
    de)
        variant D "$base" --grammar
        variant E "models/pruned/task-192/${base##*/}" --grammar
        python scripts/run_benchmark.py summarize outputs/benchmark-*.jsonl
        python scripts/summarize_experiment.py
        ;;
    f)
        upload_process=
        if [[ -f logs/modelscope_watch.pid ]]; then
            publisher=$(cat logs/modelscope_watch.pid)
            if [[ "$publisher" =~ ^[0-9]+$ && ! -s reports/modelscope_upload.json &&
                  -r "/proc/$publisher/cmdline" ]] &&
               tr '\0' '\n' < "/proc/$publisher/cmdline" | grep -qx 'scripts/modelscope_release.py'; then
                upload_process=$publisher
            fi
        fi
        variant F "$(cat reports/low_bit_verified.txt)"
        if [[ -n "$upload_process" ]]; then
            python - <<'PY'
import json
from pathlib import Path

path = Path("reports/resources-F.json")
resources = json.loads(path.read_text())
resources["first_release_upload_active_at_start"] = True
path.write_text(json.dumps(resources, indent=2) + "\n")
PY
        fi
        python scripts/run_benchmark.py summarize outputs/benchmark-*.jsonl
        if [[ -n "$upload_process" ]]; then
            python scripts/summarize_experiment.py --reports-only
            # Keep the release directory stable until the publisher commits or exits.
            while [[ ! -s reports/modelscope_upload.json ]] && kill -0 "$upload_process" 2>/dev/null; do
                sleep 15
            done
        fi
        ;;
    *)
        printf 'Usage: bash %s [abc|pilot|after-profile|de|f]\n' "$0" >&2
        exit 2
        ;;
esac
