# 校准数据、原生模板与可复现运行

训练无关剪枝需要用代表性的输入实例观察路由。结构化提取、工具调用、JSON 生成和一般文本使用不同的原生消息结构，先统一保存角色、文档、Schema、工具规格和参考答案，再交给基座的 chat template 渲染。校准计入参考答案的 token，对回答阶段的专家使用也能直接计数。正式评估只把问题和允许的上下文提交给服务，通过保留的答案在本地评分。

主校准集包含 LiquidAI 的 48 条提取、Hermes 的 32 条单轮工具、16 条 JSON 和 16 条多轮工具，以及 WikiText 的 16 条一般文本。独立主评估有 176 条，其中 16 条只测语言困惑度。每组实际生成请求为 160 条主评估加 20 条补充评估。BFCL 的 64 条参考答案都已通过固定提交的 AST 判分接口预检。

`prepare_data.py` 先保留独立评估样本，再把标准化文档、请求、Schema 和一般文本的 SHA-256 用于跨拆分去重。LiquidAI 单独保留 `test_unseen` 文档类型。WikiText 校准来自训练拆分，困惑度来自测试拆分。固定种子、样本 ID、上游修订与文件校验值见 [数据记录](../../reports/dataset_manifest.json)。

`tokenize_calibration.py` 先发送前缀并获得原生模板渲染结果，再处理带参考答案的完整序列。输入与参考输出以 token 边界区分，C++ 工具接收连续的 token ID 和目标区间。以长度 `T` 为例，路由 ID 与权重各包含 `T×8` 个元素。用任务、层、专家和输入输出阶段的累加量保存统计，内存占用随这些分组及专家数增长。原生预检处理了 512 条候选校准和 176 条主评估，验证模板、工具与已有调用历史可被该版本解析。

构建由 `build_llama_archive.sh` 读取 `SOURCE_COMMIT`。CMake 设置 `GGML_CUDA=ON` 和 `CMAKE_CUDA_ARCHITECTURES=89`，后者面向 RTX 4090 的 CUDA 架构。固定提交也提供 GGUF 读取、Qwen4 模板和模型加载器。使用同一份二进制、2048 上下文、Top-8、六层 CPU 专家卸载和关闭 MTP 的设置进行对照。

```bash
python scripts/prepare_data.py
bash scripts/run_logged.sh build_llama_archive bash scripts/build_llama_archive.sh
bash scripts/run_logged.sh pilot bash scripts/reproduce.sh pilot
```

复核一台新机器时，先运行环境记录与版本检查，再校验 GGUF 的两片 SHA-256 并核对 GPU 的 CUDA 设备。224E 用于验证装载、文本生成、裸 JSON、中文提取与工具调用，结果可在 [工程记录](../../reports/pruning_prebenchmark.md) 复核。若模型模板能渲染工具输入而得分偏低，可以分开核查工具名映射、参数 AST 和返回序列。对于推理工程面试，这套证据可以具体说明独立评估、构建可复现性与运行时观测如何定位问题。
