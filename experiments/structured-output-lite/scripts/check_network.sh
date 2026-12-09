#!/usr/bin/env bash
set -u
for pair in 'ModelScope https://modelscope.cn' 'HF-Mirror https://hf-mirror.com' 'GitHub https://github.com' \
    'Tsinghua https://pypi.tuna.tsinghua.edu.cn/simple/numpy/' 'Aliyun https://mirrors.aliyun.com/pypi/simple/numpy/' \
    'PyPI https://pypi.org/simple/numpy/' 'HuggingFace https://huggingface.co'; do
    read -r name url <<< "$pair"
    (curl -sSL --head --connect-timeout 5 --max-time 12 -o /dev/null \
         -w "$name %{http_code} %{time_total}s\n" "$url" || true) &
done
wait
