#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$PROJECT_ROOT"

download_job=${QWEN_DOWNLOAD_JOB:-download_base}
printf '%s\n' "Awaiting the two source shards and their SHA-256 checks."
while [[ ! -f "logs/$download_job.exit" ]]; do
    if ! kill -0 "$(cat "logs/$download_job.pid")" 2>/dev/null; then
        echo "Model download exited without a status" >&2
        exit 1
    fi
    sleep 15
done
test "$(cat "logs/$download_job.exit")" = 0
test "$(cat logs/build_llama_archive.exit)" = 0

bash scripts/run_logged.sh experiment_abc bash scripts/reproduce.sh "${QWEN_ABC_STAGE:-abc}"
bash scripts/run_logged.sh experiment_de bash scripts/reproduce.sh de
if bash scripts/run_logged.sh download_low_bit python scripts/download_low_bit.py >logs/download_low_bit.log 2>&1; then
    bash scripts/run_logged.sh experiment_f bash scripts/reproduce.sh f
else
    python scripts/summarize_experiment.py
    exit 1
fi
python scripts/summarize_experiment.py
