# 交付与验收

## 已完成

| 交付 | 验证 |
| --- | --- |
| 十个实验 | [Mac M4 CPU](../outputs/metrics/run.json) 与 [RTX 4090](../outputs/remote/metrics/run.json) 两套运行均完成 10/10，逐组指标和全量 CSV 已保存。 |
| 单元测试 | [Mac](../outputs/logs/pytest-mac.log) 11 通过、1 CUDA 专用项跳过；[远端 CUDA](../outputs/logs/pytest-cuda.log) 12 通过。 |
| SSD 复现 | 在外接 SSD 上直接运行自带启动脚本和 [测试](../outputs/logs/pytest-ssd.log)，复用已有 Python 及 PyTorch 缓存。 |
| 图表 | 十张分析图各有 PNG/SVG；[实际网页渲染](../outputs/figures/lab-steering.png)另行保存。 |
| 交互页面 | [14 个模块](../visualization/index.html) 支持两套设备数据；经本机环回地址运行 Chromium，检查单选、滑块、动画、页面错误及外网请求。 |
| 中文教程和源码阅读 | [15 篇学习文档](00-learning-roadmap.md)，含真实输出、公式、源码、练习及 [AI Infra 面试题](13-interview-questions.md)。 |
| PDF 合订本 | [41 页中文手册](representation-engineering-lab.pdf)，全部页面已渲染检查，15 个章节标题经文本抽取验证。 |
| Notebook | [课程 Notebook](../notebooks/representation_engineering_lab.ipynb) 的 5 个代码单元[实际执行](../outputs/logs/notebook-test.log)。 |
| 上一项目证据 | [只读快照回执](../configs/historical/source_receipt.json)记录 GGUF 元数据、张量库存与历史 A/C 的配对结果。 |
| 服务器归档 | 远端实验、日志及测试已取回 SSD。后续文档、网页及文件检查都在 Mac 完成。 |

## 未完成与边界

- 必交项与可选 PDF 已完成。历史安全探针只有四对，合成行为实验使用随机权重或模拟器，其证据范围保留在各报告中。
- 浏览器自动化工具拦截 file://。交互通过环回 HTTP 启动的 Chromium 验证，测试中无外网请求，静态文件使用相对路径和本地内嵌实验数据。
