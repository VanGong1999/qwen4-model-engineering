# Qwen4-35B-A3B-StructuredOutput-Lite-GGUF

面向 JSON、结构化提取和工具调用的 Qwen4-35B-A3B MoE 专家剪枝实验。输入为 Unsloth UD-Q4_K_XL GGUF，保留每个专家的原始量化编码。当前实验固定相同上下文、Top-K、CPU 专家卸载和模板设置来对照完整模型、混合校准剪枝和任务感知剪枝。

- [基座与分片审计](reports/model_source_audit.md)
- [模型结构与专家布局](reports/model_architecture.md)
- [开源源码审计](reports/source_code_audit.md)
- [数据来源、许可与拆分](reports/dataset_audit.md)
- [基准结果与对照](reports/benchmark_report.md)
- [结果与运行状态](reports/execution_status.md)
- [中文工程笔记](docs/learning/)

## 复现

实测环境为 Linux、RTX 4090、CUDA 12.8 和 Python 3.11。克隆后进入这个实验目录，创建虚拟环境。用于审计的完整环境见 [依赖快照](reports/requirements-observed.txt)。

```bash
python3.11 -m venv .venv
source env.sh
python -m pip install -r requirements.txt
bash scripts/fetch_public_inputs.sh
python scripts/prepare_data.py
bash scripts/run_logged.sh build_llama_archive bash scripts/build_llama_archive.sh
bash scripts/run_logged.sh download_base bash scripts/download_base.sh
bash scripts/run_logged.sh pilot bash scripts/reproduce.sh pilot
```

编译前按 [源码审计](reports/source_code_audit.md) 将固定的 llama.cpp 提交展开至 `third_party/llama.cpp-pinned`，并在该目录的 `SOURCE_COMMIT` 写入完整提交号。Moep 源码位于 `third_party/moep`，BFCL 评估采用相同审计中固定提交的小型源码副本。

在 100 GiB 盘上，224E 验证通过后先归档 `models/pruned/mixed-224/integrity.json`、`outputs/smoke224.jsonl`、相关日志与专家索引，再根据可用空间处置 224E 权重。普通 192E 可在完成 A/B/C 及保存逐条结果、困惑度、资源和完整性证据后释放。每个阶段开始前使用 `df -h /data` 检查空间并保留 15 GiB。基座和专项 192E 同时参与后续对照。

```bash
bash scripts/run_logged.sh experiment_abc bash scripts/reproduce.sh after-profile
bash scripts/run_logged.sh experiment_de bash scripts/reproduce.sh de
bash scripts/run_logged.sh download_low_bit python scripts/download_low_bit.py
bash scripts/run_logged.sh experiment_f bash scripts/reproduce.sh f
python scripts/summarize_experiment.py
```

`scripts/run_logged.sh` 保存 PID、开始时间和退出码。完整的基准详情采用 JSONL，每个请求保留输出与失败状态。专项权重、两片 SHA-256、模型卡、专家索引和基准摘要由汇总脚本写入发布目录。已发布权重的两片见 [Hugging Face](https://huggingface.co/gong0907/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF) 和 [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF)。需要向自己的私有 ModelScope 仓库上传时，使用 `scripts/modelscope_release.py upload` 并从标准输入提供令牌。上传功能依赖 `modelscope-hub==0.7.3`。

本项目代码采用 MIT 许可证。模型采用基座的 Apache-2.0 许可证。第三方代码和数据遵循各自的许可证。默认关闭 MTP 并使用同一 PLE n-gram 表。
