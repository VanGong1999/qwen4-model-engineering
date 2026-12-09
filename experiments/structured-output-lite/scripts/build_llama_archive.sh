#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$PROJECT_ROOT"
export PATH="/opt/conda/bin:$PATH"
repo=third_party/llama.cpp-pinned
cmake -S "$repo" -B "$repo/build" -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_WEBUI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMIT="$(cat "$repo/SOURCE_COMMIT")"
cmake --build "$repo/build" -j 8 --target llama-server llama-cli
"$repo/build/bin/llama-server" --version
"$repo/build/bin/llama-server" --help > reports/llama-server-help.txt
