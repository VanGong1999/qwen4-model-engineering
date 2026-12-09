#!/usr/bin/env bash
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$PROJECT_ROOT"
job=$1
shift
printf '%s\n' "$$" > "logs/$job.pid"
date -u +%FT%TZ > "logs/$job.started"
"$@"
status=$?
printf '%s\n' "$status" > "logs/$job.exit"
exit "$status"
