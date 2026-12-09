#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
cd "$PROJECT_ROOT"
repo=unsloth/Qwen4-35B-A3B-GGUF
hf_rev=252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c
dst=models/base/UD-Q4_K_XL
mkdir -p "$dst"
files=('Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf' 'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf')
sizes=(24719106144 11520258240)
hashes=(df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4)
revs=(665334bb323f5d8132b7589111c5e794695a14a1 0cf55b45d14d0748b18b60b317acef3f8acf6091)
remaining=0
for n in 0 1; do
  filename="$dst/${files[$n]}"
  if [[ ! -f "$filename" ]]; then
    partial=0
    [[ ! -f "$filename.part" ]] || partial=$(stat -c%s "$filename.part")
    (( partial <= sizes[n] ))
    remaining=$(( remaining + sizes[n] - partial ))
  fi
done
available=$(df -B1 --output=avail "$QWEN_DATA_ROOT" | tail -1)
(( available - remaining >= 15 * 1024 ** 3 )) || { echo "Insufficient disk before download"; exit 2; }
get_shard() {
  local n=$1 name path ms hf tmp
  name=${files[$n]}
  path="$dst/$name"
  tmp="$path.part"
  ms="https://modelscope.cn/models/$repo/resolve/${revs[$n]}/UD-Q4_K_XL/$name"
  hf="https://hf-mirror.com/$repo/resolve/$hf_rev/UD-Q4_K_XL/$name"
  if [[ ! -f "$path" ]]; then
    if [[ ! -f "$tmp" || $(stat -c%s "$tmp") -lt ${sizes[$n]} ]]; then
      curl --no-progress-meter -fL --retry 2 --retry-delay 2 --retry-max-time 90 --connect-timeout 10 --speed-time 45 --speed-limit 131072 -C - -o "$tmp" "$ms" ||
      curl --no-progress-meter -fL --retry 2 --retry-delay 2 --retry-max-time 90 --connect-timeout 10 --speed-time 45 --speed-limit 131072 -C - -o "$tmp" "$hf" || return 1
    fi
    [[ $(stat -c%s "$tmp") = "${sizes[$n]}" ]] || return 2
    printf '%s  %s\n' "${hashes[$n]}" "$tmp" | sha256sum -c - || return 3
    mv -- "$tmp" "$path"
  else
    [[ $(stat -c%s "$path") = "${sizes[$n]}" ]] || return 2
    printf '%s  %s\n' "${hashes[$n]}" "$path" | sha256sum -c - || return 3
  fi
  [[ $(head -c 4 "$path") = GGUF ]]
}
get_shard 0 & first=$!
get_shard 1 & second=$!
status=0
wait "$first" || status=$?
wait "$second" || status=$?
exit "$status"
