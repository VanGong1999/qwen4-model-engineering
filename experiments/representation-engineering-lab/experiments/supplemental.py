"""Chinese roadmap, source audit, summary, interview, and follow-up lessons."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMAND = "在项目根目录执行：\n\n~~~bash\nbash experiments/run_mac.sh\nbash experiments/run_mac.sh test\n~~~\n\n[纯离线网页](../visualization/index.html)。如果已有带 PyTorch 的解释器，直接用 python -m experiments.run --device cpu。"
REPRO_SCRIPT = "[完整实验入口](../experiments/run.py) · [全部实验实现](../experiments/studies.py) · [单元测试](../tests/test_lab.py) · [课程 Notebook](../notebooks/representation_engineering_lab.ipynb)"
TRACE = "[Mac M4 运行日志](../outputs/logs/cpu-run.log) · [4090 运行日志](../outputs/logs/cuda-run.log) · [CUDA 单测日志](../outputs/logs/pytest-cuda.log)"
FIG = "![端到端残差路线](../outputs/figures/01-residual-flow.png)\n\n![实验前沿](../outputs/figures/08-grid-pareto.png)"

SOURCE_AUDIT = """| 来源 | 已核实的版本与许可 | 阅读重点 |
| --- | --- | --- |
| [Arditi 等，Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717) | v3（2024-10-30）；[arXiv 非排他分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | 论文在其测试的 13 个聊天模型中研究到拒答与一个方向的关系。真实安全行为、迁移与能力影响须以论文设置解读。 |
| [Zou 等，Representation Engineering: A Top-Down Approach to AI Transparency](https://arxiv.org/abs/2310.01405) | v4（2025-03-03）；[arXiv 非排他分发许可](https://arxiv.org/licenses/nonexclusive-distrib/1.0/) | 群体级表征的读取与控制、对比数据的构造和解释局限。 |
| [Panickssery 等，Steering Llama 2 via Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) | v4（2024-07-05）；[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 对比激活均值和运行时加法；评估范围为所用模型、任务和采样设置。 |
| [Heretic](https://github.com/p-e-w/heretic) | 仓库存在并标记归档；[AGPL-3.0-or-later 的源码声明](https://github.com/p-e-w/heretic/blob/master/src/heretic/config.py) | 配置、评分器、试验调度和退化度量属于独立接口。 |
| [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | 仓库存在，MIT | [Hook 系统](https://github.com/TransformerLensOrg/TransformerLens/blob/main/docs/source/content/hook_system.md) 中的命名观察点及 ActivationCache。 |
| [Optuna](https://github.com/optuna/optuna) | 仓库存在，MIT | Study、Trial、参数采样、目标方向和 [Pareto 前沿](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.Study.html)。 |

读 Heretic 源码时，从 [main.py](https://github.com/p-e-w/heretic/blob/master/src/heretic/main.py) 确认配置进入试验调度及 Journal 存储。再读 [config.py](https://github.com/p-e-w/heretic/blob/master/src/heretic/config.py)，区分参数空间和评分函数配置。到 [Evaluator](https://github.com/p-e-w/heretic/blob/master/src/heretic/evaluator.py) 看评分器独立声明最小化、最大化或仅报告，以及如何将评分回传到 Study。最后只读 [Modifier 接口](https://github.com/p-e-w/heretic/blob/master/src/heretic/modifier.py) 的职责边界。源码来自归档后可访问页面，本项目不安装、不执行其真实行为修改流程。把可复用工程思想迁移到人工风格任务，记录目标分数、分布 KL、非目标 TV 和留出表现；这不构成对 Heretic 实际能力表现的复测。"""

INTERVIEW = """| 常见问题 | 参考答案 |
| --- | --- |
| 如何区分 attention 与 residual 更新？ | attention 返回 [B,T,D] 增量，resid_mid 是原状态和增量之和。 |
| 为什么 Q/K 带 head 维？ | 各头用独立子空间计算相似度，拼接恢复 D。 |
| Causal mask 如何验？ | 同一前缀分别单跑与在更长序列中跑，前缀输出应相等。 |
| detach 和 clone 区别？ | detach 去掉梯度关系而可共享 storage，clone 分配新存储。 |
| CPU 快照何时影响性能？ | 设备拷贝和同步可能串行化原本可以并行的工作。 |
| 如何避免 Hook 叠加？ | 用带异常清理的上下文，退出 remove，再跑无干预基准对照。 |
| DoM 为什么受噪声影响？ | 均值差噪声的每维方差约为 2σ²/n，高维误差会积累。 |
| PCA 首轴是否就是目标行为？ | 它解释最大方差，标签和行为可能与该方向不同。 |
| 如何在 O(D) 内算正交分量？ | 单位化方向后做一次点积与缩放相减。 |
| 左乘投影而 rank 仍相同可能吗？ | 可能，原像可落在投影保留的子空间，或仍保有相同维数。 |
| 为什么 KL 非对称？ | 两个顺序下的期望来自不同分布。 |
| 如何解释投影后的 Pareto 图？ | 二维隐藏了第三目标的非支配关系。 |
| GGUF 为什么一般不能直接做矩阵运算？ | 打包整数与块尺度共享，矩阵乘法会改变数值关系与编码。 |
| 历史 4/4 与 2/4 能说明什么？ | 说明该成对子集的观测差异，整体能力需要更多独立样本。 |
| 模型建议调用工具，授权在哪里做？ | 服务侧 broker 根据工具名、参数、权限与确认状态决定执行。 |"""


def extra(r):
    hist=r["10"]["historical_qwen"]
    d=r["03"]["grid"]
    a=next(v for v in d if (v["noise"],v["samples_per_group"])==(.75,8))
    b=next(v for v in d if (v["noise"],v["samples_per_group"])==(.75,512))
    quant=r["09"]["quantized"]
    peak=r["02"]["memory"]
    selected=r["08"]["selected"]
    shortlist=r["08"]["held_out"]
    results=f"""| 项目 | Mac CPU 实测 |
| --- | --- |
| 随机 Transformer | {r['01']['parameters']:,} 参数；logits {r['01']['logits_shape']} |
| Activation Capture | 整层 {peak['snapshot_bytes_full']:,} bytes；单 token {peak['snapshot_bytes_token']:,} bytes；清理通过 |
| σ=.75 的方向误差 | 8 条/组 {a['angle_mean_deg']:.2f}°；512 条/组 {b['angle_mean_deg']:.2f}° |
| 玩具矩阵 | 原矩阵秩 8；左乘秩 8；右乘秩 7 |
| 多目标 | 35 Trials，选中 {selected['trial']}；留出风格 {shortlist['style_probability']:.3f}，留出 KL {shortlist['kl']:.3f} |
| 量化输出 RMSE | INT4 {quant[0]['output_rmse']:.4f}；INT8 {quant[1]['output_rmse']:.4f} |
| 历史安全探针 | A {hist['reference_pass']}/4；C {hist['pruned_pass']}/4；配对差 {hist['paired_delta']:+.2f} |
| 权限契约 | 模拟 8/8；没有实际执行任何工具 |\n\n{TRACE}"""
    return [
("00-learning-roadmap","从零到一学习路线",[
    "沿可运行的十个实验理解残差流、向量方向、控制、权重数值与发布评估。",
    "前一个 MoE 剪枝项目已有文件布局与推理经验。补上残差、观察、数学干预与独立评价的连接。",
    "先固定模型与输入，再选择观察点；在已知真值上检验估计器；最后比较干预条件。",
    "token → embedding → 残差流 → logits → 概率 → 评估；Δ = metric(intervention) − metric(baseline)。",
    "metric 可以是目标 probe、KL、权重 MSE 或任务通过率，含义和分母必须注明。",
    "同一请求两模型分别通过与失败，记差值 −1。配对平均描述当前集合。",
    "[B,T] → [B,T,D] → [B,T,V]；投影将一个 D 维状态分解为两部分。",
    "保存 seed、dtype、device 与日志位置，结果 JSON 记录元数据，图表从它生成。",
    REPRO_SCRIPT,
    "先读第 1–2 节与 src/model.py；再读 3–6 节和 geometry；最后读 7–10 节对照输出，11–14 节用于源码和复盘。",
    COMMAND,results,FIG,
    "先对齐测量单位和分母，再解释数值。CPU、CUDA 的随机模型数值和部分舍入可能不同，指标用各自的实测文件。",
    "将真实权重和合成实验混在同一状态，例如把随机词元输出读作模型能力。",
    "论文结论保留原实验设置。本项目的方向、权重和模式均人工合成。",
    "旧项目仅作为 GGUF 元数据与历史评分的只读输入；结果、日志和图表写入独立路径。",
    "如何连续验证三层实验？答：验证想法数值恒等式、运行时作用域、最后独立行为评价。",
    "先从可视化残差流开始，动手执行复现命令，再改一个参数和比较 JSON。",
    "十组实验由同一入口运行且逐组保存。文档、代码、图表与实际指标可互相对照。",
]),
("11-source-code-reading","论文与开源实现阅读",[
    "核实论文、许可证和仓库，拆解可重用的软件工程结构。",
    "论文命题、代码实现和本项目读数回答不同问题，溯源可防止把一处结论外推。",
    SOURCE_AUDIT,
    "工程数据流为 Config → Trial → Score[] → Constraint/Pareto → Report。",
    "Config 表示输入与实现选择，Trial 保存一次候选参数与 seed，Score[] 保存同一候选的多项指标。",
    "候选甲风格 .4、KL .13、TV .04；乙 .35、.18、.06。甲在三项均更好，乙被支配。若评分器只记录参数，无从验证该判断。",
    "源码读出以 [B,T,D] 为例；评分每个 Trial 产生 [3]，35 次构成 [35,3] 的结果表。",
    "阅读实现时关注是否缓存全 logits 或只保存标量。日志与模型缓存分别管理，便于恢复和对照。",
    REPRO_SCRIPT,
    "本实现以 JSON 配置和五个工具函数拆分实验，search_study 用小网格替代外部依赖。保存真实结果和留出。",
    COMMAND,results,
    "![试验记录及 Pareto](../outputs/figures/08-grid-pareto.svg)",
    "历史论文报告的拒答、激活控制结果归属原作者。当前机测为十个合成实验以及旧四条探针的统计。",
    "混淆论文许可和仓库许可，或把仓库当前配置误当论文全部数据。本课引用公开入口，并记录版本。",
    "对新研究先复现纸面例子与合成任务，明确数据分组、模型版本和可观测节点。",
    "观察点机制可对比 TransformerLens 和 llama.cpp。工作流通过配置、不可变快照与日志维持可审计性。",
    "如果只给最佳 Trial 不给输入和结果表，如何甄别权衡？答：无法核对，至少保留全部目标和每个 Trial 参数。",
    "读 Evaluator 与 Optuna 的 Study API，写出它们各自应承担的参数职责。",
    "本课读源码接口和评估设计，实验采用独立玩具数据与本地代码。",
]),
("12-experiment-summary","实验结果与证据汇总",[
    "复核十组实验的完整性并按证据范围解读。",
    "避免用少数漂亮曲线把范围扩大到整模型或全部能力。",
    "先核对设备、seed、分母和切分，再比较格点或成对样本。原始记录、派生图和文字结论分别可追踪。",
    "Δ_metric=metric(changed)−metric(control)；相对变化 Δ_metric/control 仅在 control 非零时有定义。",
    "changed/control 为同条件干预和对照。极小误差报绝对容差。",
    "若控制项为 0，误差从 0 变为 10⁻⁷，无法定义相对百分比。直接报告 10⁻⁷ 和 dtype。",
    "数值向量可能 [D]，词表分布 [V]，前沿数据 [35,3]，配对历史 [4,2]。",
    "CUDA allocator 与进程 RSS 口径不同。当前十组 CPU 和 CUDA 的 JSON 分目录保存。",
    REPRO_SCRIPT,
    "run.py 每个实验即时写 JSON，最后保存 CSV、图表和运行元信息。视觉模块加载由 JSON 生成的离线数据文件。",
    COMMAND,results,FIG,
    "独立设备前向随机轨迹、实现和浮点误差会不同，统计相近不意味着逐值相等。合成任务不衡量真实语言生成。",
    "忽略零干预对照、丢弃失败样本或只写最优一次。交付漏存 seed 会降低复现性。",
    "真实模型上还需独立版本、真实任务、指标覆盖和充分样本。历史四条结果在本课只作评估读法。",
    "macOS CPU 是稳定继续学习路径，4090 的实测日志作为另一设备证据，无需依赖剩余服务器时间。",
    "测试全部通过是否保证研究假设成立？答：测试覆盖代码性质，研究结论还取决于数据和实验设计。",
    "读两套 run.json 和第 5 节结果，用表格列出 API 不变项与数值变化项。",
    "本项目的有效结论限于随机模型、玩具矩阵、模拟 broker 及四条历史记录。",
]),
("13-interview-questions","AI Infra 面试题与参考答案",[
    "把数学性质、推理机制和工程验证讲成可操作的面试解答。",
    "面试常要求从 Shape、内存、数值误差一路解释行为，而非背概念。",
    "先说具体张量与分母，再说明可执行的验证步骤，最后界定结果适用范围。",
    "R′=R+f(LN(R))；x⊥=x−(x·û)û；KL=H(P,Q)−H(P)。",
    "R 为 residual，f 为支路，x、û 在同一坐标空间，P/Q 为同词表分布。",
    "D=64 的 [2,12,D] float32 数据占 6,144 bytes。抓单 token 数据为 512 bytes，但 view 可能引用完整 storage。",
    "[B,T,D] 与 [B,T,V] 的最后一维含义不同，权重 [out,in] 与批量 GEMM 使用转置。",
    "区分逻辑元素字节、storage 和 allocator 预留；只报告实际测量口径。",
    REPRO_SCRIPT,
    "以测试中因果前缀、Hook 回退、投影矩阵、KL 与权限检查为可执行佐证。",
    COMMAND,results,FIG,
    "跨设备的数值差异可用 dtype、随机初始化、后端及统计口径解释。",
    "口述没有容差或 Shape。把 readout probe 误当作行为真值，或混淆训练和推理的状态。",
    "先解释玩具观测如何推向设计良好的真实研究，再交代不可直接外推的边界。",
    "把 Hook 通信成本、GGUF weight layout、离线评测分母与发布风险放进同一解释。",
    INTERVIEW,
    "任选三题画出数据流图，再用 pytest 的测试名解释如何验证你的推断。",
    "完整回答要包含输入、输出、正确性条件、实验和失效模式。",
]),
("14-further-learning","进一步学习与扩展练习",[
    "在 CPU 上完成从单方向到子空间、统计验证与源码比较的学习计划。",
    "先复用受控合成实验跨过理论与工程的鸿沟，再阅读复杂模型行为。",
    "可改变一个变量并预先给出预测的实验优于扩大模型规模。多 seed、留出与负对照有助于评估稳健性。",
    "多轴正交补为 P=I−QQᵀ，条件 QᵀQ=I；方向角通过 arccos(cosine) 恢复。",
    "Q 的列是一组正交单位方向，D×k，P 为 D×D。不同 seed 给出估计分布，而不是只给一个点。",
    "在三维取 Q=[e₁,e₂]，P 把 (2,3,4) 变为 (0,0,4)。改用不正交的两列时 QR 正交化后再计算。",
    "Q [D,k]，x [D]，Qᵀx [k]；无需构造 D² 矩阵即可计算 x−Q(Qᵀx)。",
    "缓存 Q 与固定随机状态，不保存所有高维输入；用机制测试验证 hook 与量化布局。",
    REPRO_SCRIPT,
    "先扩 03 的数据生成器，再扩 04 投影，使用原试验和独立留出检查，再加一项单元测试。",
    COMMAND,results,
    "![方向估计当前基准](../outputs/figures/03-direction-error.png)",
    "原结果提供基线。新增实验要区分重复验证和扩展假设，不用同一数据决定预期。",
    "一次同时更换 dtype、维数和噪声会失去控制。探索之后需要新的固定评估。",
    "推荐顺序：读 [RepE](https://arxiv.org/abs/2310.01405) 的定义，读 [CAA](https://arxiv.org/abs/2312.06681) 的指标，再读 [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) 的 HookCache。",
    "外接 SSD 保存源码、JSON、图与 Markdown；本地设备可持续运行。部署比较扩展到带预算的多目标。",
    "为何需要负对照？答：等幅无关方向可区分整体尺度效应和目标方向的特异性。",
    "三步练习：加入无关方向负对照；用 QR 处理双轴；改量化块尺寸并解释方向误差。",
    "把扩展落实成可复现的小实验，记录假设、证据、边界和复盘。",
]),
]
