#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$PROJECT_ROOT"
runtime=third_party/llama.cpp-pinned
mkdir -p tools/bin
for program in profile_experts perplexity_subset template_preflight; do
    g++ -O3 -std=c++17 -o "tools/bin/$program" "scripts/$program.cpp" \
        -I"$runtime/include" -I"$runtime/common" -I"$runtime/ggml/include" -I"$runtime/vendor" \
        -L"$runtime/build/bin" -lllama-common -lllama -lggml -lggml-base \
        -Wl,-rpath,"$PROJECT_ROOT/$runtime/build/bin"
    if [[ "$program" != template_preflight ]]; then
        "tools/bin/$program" --help > "reports/$program-help.txt" 2>&1
    fi
done
