#!/usr/bin/env bash
# Resolve the two external build/dataset roots from their recorded revisions.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$PROJECT_ROOT"
mkdir -p third_party data/raw/BFCL/possible_answer
llama_rev=d2640767401fd480bd939b18209b460b57a648a4
llama=third_party/llama.cpp-pinned
if [[ ! -f "$llama/SOURCE_COMMIT" ]]; then
  tmp=$(mktemp -d "$PROJECT_ROOT/third_party/llama-src.XXXXXX")
  trap 'rm -f "$tmp/archive.tar.gz"; rmdir "$tmp" 2>/dev/null || true' EXIT
  curl -fLsS --retry 3 -o "$tmp/archive.tar.gz" "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$llama_rev"
  mkdir -p "$llama"
  tar -xzf "$tmp/archive.tar.gz" --strip-components=1 -C "$llama"
  printf '%s\n' "$llama_rev" > "$llama/SOURCE_COMMIT"
fi
test "$(cat "$llama/SOURCE_COMMIT")" = "$llama_rev"
bfcl_rev=$(cat third_party/bfcl-subset/SOURCE_COMMIT)
base="https://raw.githubusercontent.com/ShishirPatil/gorilla/$bfcl_rev/berkeley-function-call-leaderboard/bfcl_eval/data"
for name in simple_python multiple parallel parallel_multiple; do
  for prefix in '' 'possible_answer/'; do
    path="${prefix}BFCL_v4_${name}.json"
    out="data/raw/BFCL/$path"
    if [[ ! -s "$out" ]]; then
      curl -fLsS --retry 3 -o "$out.part" "$base/$path"
      mv -f "$out.part" "$out"
    fi
  done
done
cp model-card/LICENSE data/raw/LICENSE
python scripts/download_datasets.py
