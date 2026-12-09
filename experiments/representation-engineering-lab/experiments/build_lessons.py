"""Build the Chinese course from authored prose and generated observations."""
import ast
import json
from pathlib import Path

from experiments.lesson_content import CORE

ROOT = Path(__file__).resolve().parents[1]

HEADINGS = [
    "学习目标","为什么需要这项技术","第一性原理","数学公式","变量含义","手算例子",
    "张量 Shape","内存布局","完整实验代码","代码逐段解释","实际运行命令","实测输出",
    "实验图表","结果分析","常见错误","实际模型研究","GGUF、llama.cpp 与 AI Infra",
    "面试问题及参考答案","练习","总结",
]
FIGURES = [
    "01-residual-flow","02-activation-heatmaps","03-direction-error","04-orthogonal-projection",
    "05-steering","06-weight-map","07-kl-divergence","08-grid-pareto","09-quantization","10-evaluation",
]


def table(header, rows):
    lines = ["| "+" | ".join(header)+" |", "| "+" | ".join("---" for _ in header)+" |"]
    lines.extend("| "+" | ".join(str(v) for v in row)+" |" for row in rows)
    return "\n".join(lines)


def small(v):
    return f"{v:.5g}" if isinstance(v, float) else v


def evidence(r, index):
    j = r[f"{index:02d}"]
    if index == 1:
        return table(["观察点","Shape"],[(n,str(s)) for n,s in j["observation_shapes"].items()]) + f"\n\n参数共 {j['parameters']:,}，第一个样本最后 token 的贪心 ID 为 {j['greedy_token']}。"
    if index == 2:
        layout = table(["点位","Shape","RMS"],[(n,g["shape"],small(g["rms"])) for n,g in j["activation"].items()
                        if n in {"embedding","logits","blocks.0.attention","blocks.0.mlp","blocks.3.resid_post"}])
        return layout+"\n\n"+table(["内存指标","实测值（字节）"],[(x,v if v is not None else "CPU 不适用") for x,v in j["memory"].items()])+f"\n\n清理通过 {j['cleanup']}。"
    if index == 3:
        return table(["噪声 σ","每组 n","平均余弦","平均角度 °","第 10–90 分位 °"],[
            (v["noise"],v["samples_per_group"],small(v["cosine_mean"]),small(v["angle_mean_deg"]),
            f"{small(v['q10_deg'])}–{small(v['q90_deg'])}") for v in j["grid"]
        ])+f"\n\n首个主方向与植入真值的绝对余弦为 {small(j['pca_first_component_abs_cosine'])}。"
    if index == 4:
        return table(["D","dtype","‖x‖","‖x∥‖","‖x⊥‖","正交残差","幂等误差","秩"],
                     [[small(v[k]) for k in ("dimensions","dtype","original_norm","parallel_norm","perpendicular_norm",
                       "orthogonality_error","idempotence_error","rank")] for v in j["checks"]])
    if index == 5:
        return table(["层","α","Hidden L2","隐藏余弦","Logits RMS","概率 TV","Probe","非目标 TV"],
            [[small(v[k]) for k in ("layer","alpha","hidden_l2_change","hidden_cosine","logits_rms_change",
            "probability_total_variation","style_probe_probability","non_target_conditional_tv")]
            for v in j["sweep"] if v["alpha"] in (-4,0,4)])+f"\n\n清理后的基准恢复 {j['baseline_restored']}。"
    if index == 6:
        return table(["变换","Shape","秩","更新秩","Frobenius","u 坐标 RMS","输出恒等式误差"],
            [[small(v[k]) for k in ("variant","shape","rank","delta_rank","frobenius","output_along_u_rms","max_identity_error")]
             for v in j["variants"]])+f"\n\n原始权重保持一致 {j['original_layer_weights_unchanged']}。输入方向消除误差 {small(j['input_annihilation_error'])}。"
    if index == 7:
        return table(["T","α","Entropy","Cross Entropy","KL 正向","KL 反向","目标概率"],
            [[small(v[k]) for k in ("temperature","alpha","entropy","cross_entropy","kl_forward","kl_reverse","style_probability")]
            for v in j["distribution_sweep"] if v["alpha"] in (0,.1,2,4)])
    if index == 8:
        return f"实际执行 {len(j['trials'])} 次，非支配 Trial 共 {len(j['pareto_indices'])} 次。\n\n"+table(
            ["集合","目标概率","KL","非目标 TV"],[(name,*[small(v[k]) for k in ("style_probability","kl","non_target_tv")])
            for name,v in [("校准选择",j["selected"]),("独立留出",j["held_out"]),("留出基准",j["held_out_baseline"])]]
        )+f"\n\n所选 Trial {j['selected']['trial']}，α={j['selected']['alpha']}，mix={j['selected']['mix']}。"
    if index == 9:
        return table(["位宽","MSE","余弦","最大绝对误差","输出 RMSE","估计方向余弦"],
            [[small(v[k]) for k in ("bits","weight_mse","weight_cosine","weight_max_abs_error","output_rmse","direction_cosine")]
            for v in j["quantized"]])+f"\n\n真实只读库存共 {j['inventory']['tensor_count']} 个张量，量化类型统计 {j['inventory']['quantizations']}。"
    h=j["historical_qwen"]
    return table(["无害拆分","样本","误拒答","完成"],[(name,v["n_benign"],v["false_refusals"],v["completed"]) for name,v in
        j["simulated_benign_splits"].items()])+f"\n\n历史 A {h['reference_pass']}/{h['n']}，专项 C {h['pruned_pass']}/{h['n']}；配对差 {h['paired_delta']}，百分位区间 {h['paired_percentile95']}。模拟权限契约通过 {sum(v['allowed']==v['expected'] for v in j['mock_permissions'])}/{len(j['mock_permissions'])}。"


def actual_links(i):
    return f"[Mac CPU JSON](../outputs/metrics/{i:02d}.json) · [RTX 4090 JSON](../outputs/remote/metrics/{i:02d}.json) · [CPU 日志](../outputs/logs/cpu-run.log) · [CUDA 日志](../outputs/logs/cuda-run.log)"


def write_chapter(stem, title, parts):
    assert len(parts)==len(HEADINGS), (stem,len(parts))
    text=[f"# {title}","", "[返回课程路线](00-learning-roadmap.md) · [打开离线可视化](../visualization/index.html)",""]
    for i, (heading, body) in enumerate(zip(HEADINGS,parts),1):
        text.extend((f"## {i:02d} {heading}","",body,""))
    (ROOT/"docs"/(stem+".md")).write_text("\n".join(text))


def code_excerpt(i):
    functions = ["observe","observe","direction_study","projection_study","steering_study",
                 "weight_study","kl_study","search_study","quantization_study","evaluation_study"]
    source = (ROOT/"experiments/studies.py").read_text()
    tree=ast.parse(source)
    function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name==functions[i-1])
    body=ast.get_source_segment(source,function)
    return "[模型与 Hook](../src/model.py) · [数学函数](../src/geometry.py) · [评估函数](../src/evaluation.py) · [完整实验模块](../experiments/studies.py) · [可运行入口](../experiments/run.py)\n\n当前实验函数的完整实现如下，依赖由上方完整模块导入。\n\n"+chr(96)*3+"python\n"+body+"\n"+chr(96)*3


def main():
    from experiments.supplemental import extra
    r={p.stem:json.loads(p.read_text()) for p in (ROOT/"outputs/metrics").glob("*.json")}
    for i,(stem, values) in enumerate(CORE.items(),1):
        title, goal, why, first, formula, variables, hand, shape, memory, implementation, result, mistake, research, infra, interview, exercise, takeaway = values
        command=chr(96)*3+"bash\nbash experiments/run_mac.sh\n"+chr(96)*3+f"\n\n该命令复跑十组。当前章节读取 outputs/metrics/{i:02d}.json。远端运行参数见 [README](../README.md)。"
        measured=f"Mac M4 CPU · PyTorch {r['run']['torch']} · seed {r['run']['seed']}。{actual_links(i)}\n\n"+evidence(r,i)
        image=f"![本节实测图](../outputs/figures/{FIGURES[i-1]}.png)\n\n[SVG 原图](../outputs/figures/{FIGURES[i-1]}.svg)"
        write_chapter(stem,title,[goal,why,first,formula,variables,hand,shape,memory,code_excerpt(i),
                                  implementation,command,measured,image,result,mistake,research,infra,interview,exercise,takeaway])
    for stem,title,parts in extra(r):
        write_chapter(stem,title,parts)


if __name__ == "__main__":
    main()
