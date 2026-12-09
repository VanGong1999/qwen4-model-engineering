#!/usr/bin/env bash
set -u
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
export PATH="/opt/conda/bin:$PATH"
date -u +%FT%TZ
hostname
uname -a
cat /etc/os-release
nproc
free -h
printf 'Container memory.max '
cat /sys/fs/cgroup/memory.max
df -h "$QWEN_DATA_ROOT"
df -B1 "$QWEN_DATA_ROOT"
lsblk -o NAME,SIZE,FSTYPE
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv
python --version
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
nvcc --version
gcc --version | head -1
cmake --version | head -1
git --version
