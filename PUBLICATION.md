# 公开归档说明

## 实验、资料与链接

- 项目保留两套独立的源码、测试和复现入口。GitHub Pages 的过程、表格、图册和中文阅读页由 tools/build_site.py 从已归档证据生成。
- Qwen4 实验包含 A–F 聚合与配对统计、1,080 条逐条测量、96 段 WikiText 记录、912 个张量的清单、专家映射、覆盖率、激活统计数组和完整性验证。可按文件直接检索，也可用站内筛选、直方图和 CSV 下载。
- 表征实验保留十组的 CPU/CUDA 指标、CSV、测试日志、Notebook、原交互站、20 个科学图文件和中文 PDF。既有 Qwen4 历史探针只作四条配对证据。
- 逐条公开评测保留样本 ID、拆分、判分、状态和计时，删除原始生成文本、工具参数与反馈文字。原文按数据清单和上游许可复现。候选归档中的原始校验清单保留历史记录的身份，无需用来校验裁过文本字段的公开文件。
- 模型完整权重使用 [Hugging Face](https://huggingface.co/gong0907/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF) 和 [ModelScope](https://modelscope.cn/models/gongfan990/Qwen4-35B-A3B-StructuredOutput-Lite-GGUF) 的已验证公开副本。
- 整理的入口支持克隆目录，设备、路径与缓存可按 README 配置。历史测量值源自原运行产物。

## 许可

剪枝代码的 MIT、GGUF 权重的 Apache-2.0、第三方评分库和 Moep 的许可分别保存在对应目录。表征工程沿用原项目的版权状态。数据与论文各自依其上游许可，来源在相关审计与中文课程中列出。
