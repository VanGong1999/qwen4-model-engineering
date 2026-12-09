#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project=$(pwd -P)
previous_dir="$project/../structured-output-lite"
python_bin=${PYTHON:-"$previous_dir/.venv/bin/python"}
if [[ ! -x "$python_bin" ]]; then python_bin=${PYTHON:-python3}; fi
if ! "$python_bin" -c 'import torch,numpy,matplotlib' >/dev/null 2>&1; then
    cache=${UV_CACHE_DIR:-"$HOME/.cache/uv"}
    for torch_dir in "$cache"/archive-v0/*/torch; do
        [[ -f "$torch_dir/__init__.py" ]] || continue
        candidate="${torch_dir%/torch}${PYTHONPATH:+:$PYTHONPATH}"
        if PYTHONPATH="$candidate" "$python_bin" -c 'import torch,numpy,matplotlib' >/dev/null 2>&1; then
            export PYTHONPATH="$candidate"
            break
        fi
    done
fi
"$python_bin" -c 'import torch,numpy,matplotlib' >/dev/null
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=${MPLCONFIGDIR:-"${TMPDIR:-/tmp}/representation-lab-matplotlib"}
if [[ "${1:-}" == "test" ]]; then
    shift
    exec "$python_bin" -m pytest -q -p no:cacheprovider "$@"
fi
args=()
if [[ -d "$previous_dir/reports" ]]; then args=(--previous "$previous_dir/reports"); fi
exec "$python_bin" -m experiments.run --device cpu ${args[@]+"${args[@]}"} "$@"
