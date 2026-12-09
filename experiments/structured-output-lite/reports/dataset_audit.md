# 数据集审计

| 数据 | 许可 | 使用方式 |
| --- | --- | --- |
| LiquidAI structured-extraction | Apache-2.0 | 48 条校准，32 条 test，32 条 test_unseen。使用来源自带 Schema、答案和文档类型 |
| Hermes Function Calling v1 | Apache-2.0 | 32 条单轮、16 条 JSON、16 条多轮校准。额外 16 条多轮评估 |
| WikiText-2 raw | CC BY-SA 3.0 / GFDL | 16 条训练拆分校准，16 条测试拆分做 teacher-forced NLL |
| JSONSchemaBench | MIT | Github_easy 和 Github_medium 各 16 条，按原始 Schema 判分 |
| BFCL v4 | Apache-2.0 | simple_python、multiple、parallel、parallel_multiple 各 16 条。官方 AST Checker 判分 |
| xLAM 60k | CC BY 4.0，需要官方访问授权 | 采用公开 Hermes 作为校准来源 |

[LiquidAI](https://huggingface.co/datasets/LiquidAI/structured-extraction) · [Hermes](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) · [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) · [JSONSchemaBench](https://huggingface.co/datasets/epfl-dlab/JSONSchemaBench) · [BFCL](https://github.com/ShishirPatil/gorilla) · [xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)

主校准 128 条，主评估 176 条。扩展校准池包含原来的 128 条及另选 384 条。评估优先锁定，然后按标准化文档、用户请求、Schema 或文本的 SHA-256 进行跨拆分去重。LiquidAI 验证了 train 与 test_unseen 的文档类型无交集。主评估有 16 条中文来源文档，另外包含英语、法语、西班牙语、日语和德语。它们均使用原始语言资料和原始标注。

Hermes 多轮样本利用来源中的并行工具调用和原始工具结果。把第一个已有调用及其结果放到上下文中，再要求模型补全其余原始调用。这个派生任务覆盖多轮跟进和并行调用，单独于 BFCL 官方子集报告。4 条手工安全样本测的是结构化提取时的提示注入抗性。

固定种子、样本 ID、来源拆分、公开文件修订和校验值见 `dataset_manifest.json`。正式评分保留生成失败、无效 JSON、截断以及评分错误。

## 中文补充候选

ACEBench 有独立中文数据、真实的 API 规格字段和可直接检查的参考调用。固定 GitHub 提交的许可证为 MIT。其 Agent 家族包含模拟环境和可能依赖模型模拟器的场景，选择正式校准来源前需要先限定可纯程序判分的类别，并对工具与请求做跨语言去重。首轮专项实验沿用固定 BFCL 子集与 LiquidAI 中文样本，以维持样本配比。

[ModelScope ACEBench 数据](https://modelscope.cn/datasets/evalscope/acebench) · [固定版本 MIT 许可](https://github.com/chenchen0103/ACEBench/blob/56dd66cf6439b0d9655ee1b353e4cd745c6f664e/LICENSE.md)

InstructIE 有中文主题 Schema 和关系三元组参考答案。训练及验证文件字段定义不同，主题关系 Schema 与本项目所用的 JSON Schema 文档提取协议有差异。其公开数据卡未明确显示可核实的许可证和可独立判分的函数参数字段，因此当前未纳入。中文文档提取沿用 Apache-2.0 的 LiquidAI 样本。

[ModelScope InstructIE](https://www.modelscope.cn/datasets/ZJUNLP/InstructIE/) · [数据字段说明](https://huggingface.co/datasets/zjunlp/InstructIE)

64 条 BFCL 样本的参考答案经过离线预检。对多答案和嵌套参数进行有限枚举后，64 条均能构造至少一个通过官方 AST 检查的调用。此结果验证参考答案与评分器的接口，模型运行成绩由单独基准产生。
