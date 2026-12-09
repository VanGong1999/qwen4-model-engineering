# LLM 表征工程实验室

面向已经做过 MoE 剪枝与 GGUF 校验、希望系统理解残差流和激活干预的学习者。十组实验使用随机初始化的小 Transformer、合成张量、独立随机线性层和无害的人工风格标签。真实 StructuredOutput-Lite 资料仅作为 GGUF 元数据和历史评分的只读来源。

[课程路线](docs/00-learning-roadmap.md) · [离线互动网站](visualization/index.html) · [实验总结](docs/12-experiment-summary.md) · [面试题](docs/13-interview-questions.md) · [执行验收](docs/STATUS.md) · [41 页中文 PDF](docs/representation-engineering-lab.pdf)

## 在 Mac 上复现

双击打开 visualization/index.html 可离线使用十四个交互模块。各模块能切换 Mac M4 CPU 和 RTX 4090 的实际记录；余弦和二维投影明确标注为浏览器教学模拟。

~~~bash
bash experiments/run_mac.sh
bash experiments/run_mac.sh test
python3 -m experiments.build_viewer
python3 -m experiments.build_lessons
~~~

启动脚本优先复用 SSD 相邻项目的现有 Python，也可用 PYTHON 指向已有解释器。已在这台 Mac 上验证了可直接引用 UV 已展开的 PyTorch 2.8.0 缓存，脚本会寻找与解释器兼容的缓存，无需重新安装 PyTorch。生成的图表和摘要写入本项目 outputs；源缓存和旧项目不变。若已有可用的 PyTorch 环境，可运行如下命令。

~~~bash
python -m experiments.run --device cpu
python -m pytest -q -p no:cacheprovider
~~~

如果每次复跑要保留已交付的基准记录，请给 run_mac.sh 传入 --output outputs/my-run。远端曾复用已有 Python 3.11 和 PyTorch 2.7.1+cu128。下列命令是远端复现示例，当前学习不依赖远端。

~~~bash
python -m experiments.run --device auto --output outputs/remote --no-figures
LAB_TEST_METRICS=outputs/remote/metrics python -m pytest -q -p no:cacheprovider
~~~

## 十个实验与中文章节

| 实验 | 章节 | CSV |
| --- | --- | --- |
| 1 | [Transformer 残差流](docs/01-transformer-residual-stream.md) | [Shapes](outputs/metrics/shapes.csv) |
| 2 | [Activation Hook](docs/02-activation-hooks.md) | [激活](outputs/metrics/activations.csv) |
| 3 | [方向估计与 PCA](docs/03-representation-directions.md) | [方向试验](outputs/metrics/direction.csv) |
| 4 | [向量投影](docs/04-vector-projection.md) | [投影校验](outputs/metrics/projection.csv) |
| 5 | [Activation Steering](docs/05-activation-steering.md) | [强度和层](outputs/metrics/steering.csv) |
| 6 | [玩具 Linear 正交化](docs/06-weight-orthogonalization.md) | [矩阵检查](outputs/metrics/weight_maps.csv) |
| 7 | [KL Divergence](docs/07-kl-divergence.md) | [温度与 KL](outputs/metrics/kl.csv) |
| 8 | [多目标优化](docs/08-multi-objective-optimization.md) | [35 次试验](outputs/metrics/trials.csv) |
| 9 | [GGUF 与量化误差](docs/09-gguf-and-quantization.md) | [精度对比](outputs/metrics/quantization.csv) |
| 10 | [安全与能力评估](docs/10-model-safety-evaluation.md) | [无害请求](outputs/metrics/benign_requests.csv) · [Mock 权限](outputs/metrics/permissions.csv) |

[论文及开源源码](docs/11-source-code-reading.md) · [进一步学习](docs/14-further-learning.md) · [Notebook](notebooks/representation_engineering_lab.ipynb)

## 真实记录

- [CPU 运行环境](outputs/metrics/run.json) · [CPU 原始日志](outputs/logs/cpu-run.log) · [CPU 单测](outputs/logs/pytest-mac.log)
- [CUDA 运行环境](outputs/remote/metrics/run.json) · [CUDA 原始日志](outputs/logs/cuda-run.log) · [CUDA 单测](outputs/logs/pytest-cuda.log)
- [浏览器交互验证](outputs/logs/browser-test.log) · [十组 PNG 和 SVG 图表](outputs/figures/)
- [历史资料只读来源](configs/historical/source_receipt.json)。历史 A 4/4、C 2/4 只说明这四对探针的观测。
