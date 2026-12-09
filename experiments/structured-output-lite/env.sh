#!/usr/bin/env bash
export PROJECT_ROOT
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export QWEN_DATA_ROOT=${QWEN_DATA_ROOT:-"$PROJECT_ROOT"}
export HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
export HF_HOME=${HF_HOME:-"$PROJECT_ROOT/.cache/huggingface"}
export HF_HUB_CACHE=${HF_HUB_CACHE:-"$HF_HOME/hub"}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-"$HF_HOME/datasets"}
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_ETAG_TIMEOUT=15
export HF_HUB_DOWNLOAD_TIMEOUT=120
export MODELSCOPE_CACHE=${MODELSCOPE_CACHE:-"$PROJECT_ROOT/.cache/modelscope"}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-"$PROJECT_ROOT/.cache/pip"}
export UV_CACHE_DIR=${UV_CACHE_DIR:-"$PROJECT_ROOT/.cache/uv"}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
export PATH="$PROJECT_ROOT/.venv/bin:$CUDA_HOME/bin:$PATH"
