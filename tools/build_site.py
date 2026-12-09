#!/usr/bin/env python3
"""Publish a static, dependency-free reading and data browser from experiment evidence."""
from collections import Counter
import csv
import hashlib
from html import escape
import json
from pathlib import Path
import re
import shutil
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
ONE = ROOT / "experiments/structured-output-lite"
TWO = ROOT / "experiments/representation-engineering-lab"
REPO = "https://github.com/VanGong1999/qwen4-model-engineering"
FILES = {}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def source_link(path):
    return REPO + "/blob/main/" + quote(path.relative_to(ROOT).as_posix(), safe="/")


def site_asset(path):
    if path not in FILES:
        tag = hashlib.sha256(str(path.relative_to(ROOT)).encode()).hexdigest()[:8]
        target = SITE / "assets" / f"{path.stem}-{tag}{path.suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        FILES[path] = target
    return FILES[path]


def slug(path):
    project = "pruning" if ONE in path.parents else "representation"
    return project + "-" + re.sub(r"[^a-zA-Z0-9一-龥-]+", "-", path.relative_to(ONE if ONE in path.parents else TWO).with_suffix("").as_posix()).strip("-").lower()


def page_href(source, destination):
    if destination.startswith(("http://", "https://", "mailto:", "#")):
        return destination
    file_part, _, fragment = destination.partition("#")
    resolved = (source.parent / file_part).resolve()
    if not resolved.is_relative_to(ROOT) or not resolved.exists():
        return None
    if resolved.is_file() and resolved.suffix == ".md" and (ONE in resolved.parents or TWO in resolved.parents):
        target = slug(resolved) + ".html"
    elif resolved.suffix.lower() in {".png", ".svg", ".pdf", ".jpg", ".webp"}:
        target = "../" + site_asset(resolved).relative_to(SITE).as_posix()
    else:
        target = source_link(resolved).replace("/blob/main/", "/tree/main/") if resolved.is_dir() else source_link(resolved)
    return target + ("#" + fragment if fragment else "")


INLINE = re.compile(r'(!?)\[([^]]+)\]\(([^)]+)\)|\x60([^\x60]+)\x60|\*\*([^*]+)\*\*')


def inline(text, source):
    out = []
    start = 0
    for match in INLINE.finditer(text):
        out.append(escape(text[start:match.start()]))
        image, label, dest, code, strong = match.groups()
        if code:
            out.append(f"<code>{escape(code)}</code>")
        elif strong:
            out.append(f"<strong>{escape(strong)}</strong>")
        else:
            href = page_href(source, dest.strip().strip("<>"))
            if not href:
                out.append(escape(label))
            elif image and not href.startswith(("http:", "https:")):
                out.append(f'<img src="{escape(href, quote=True)}" alt="{escape(label, quote=True)}" loading="lazy">')
            else:
                out.append(f'<a href="{escape(href, quote=True)}">{escape(label)}</a>')
        start = match.end()
    out.append(escape(text[start:]))
    return "".join(out)


def render_markdown(source):
    lines = source.read_text(encoding="utf-8").splitlines()
    if lines and lines[0] == "---" and "---" in lines[1:]:
        lines = lines[lines[1:].index("---") + 2:]
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith(("~~~", chr(96) * 3)):
            end = i + 1
            while end < len(lines) and not lines[end].startswith(line[:3]):
                end += 1
            out.append("<pre><code>" + escape("\n".join(lines[i+1:end])) + "</code></pre>")
            i = end + 1
            continue
        if line.startswith("|") and i+1 < len(lines) and lines[i+1].startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i].strip("|").split("|"))
                i += 1
            out.append('<div class="table-scroll"><table><thead><tr>' +
                       "".join("<th>" + inline(cell.strip(), source) + "</th>" for cell in rows[0]) +
                       "</tr></thead><tbody>")
            for row in rows[2:]:
                out.append("<tr>" + "".join("<td>" + inline(cell.strip(), source) + "</td>" for cell in row) + "</tr>")
            out.append("</tbody></table></div>")
            continue
        heading = re.fullmatch(r"(#{1,6})\s+(.+)", line)
        if heading:
            level = max(2, len(heading[1]))
            name = re.sub(r"[^\w\- ]", "", heading[2].lower()).strip().replace(" ", "-")
            out.append(f'<h{level} id="{escape(name, quote=True)}">{inline(heading[2], source)}</h{level}>')
        elif line.startswith(("- ", "* ")):
            items = []
            while i < len(lines) and lines[i].startswith(("- ", "* ")):
                items.append("<li>" + inline(lines[i][2:], source) + "</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif line.startswith("> "):
            out.append("<blockquote>" + inline(line[2:], source) + "</blockquote>")
        else:
            out.append("<p>" + inline(line, source) + "</p>")
        i += 1
    return "\n".join(out)


def make_library():
    library = []
    pages = SITE / "library"
    pages.mkdir(parents=True, exist_ok=True)
    for root, project in ((ONE, "GGUF 剪枝"), (TWO, "表征工程")):
        sources = [root/"README.md", *sorted((root/"docs").rglob("*.md"))]
        if root == ONE:
            sources += sorted((root/"reports").glob("*.md")) + [root/"model-card/README.md", root/"model-card/README_en.md"]
        for source in sources:
            raw = source.read_text(encoding="utf-8").splitlines()
            title = next((line[2:].strip() for line in raw if line.startswith("# ")), source.stem)
            if source.parent.name == "model-card":
                title = "发布模型卡 · " + ("English" if source.stem.endswith("_en") else "中文")
            if source == root/"README.md":
                title = "项目说明与复现"
            subtitle = next((line.strip() for line in raw if line and not re.match(r"^(#|[!|\[-]|~~~|---)", line)
                             and ":" not in line[:15]), "")[:108]
            path = pages / (slug(source) + ".html")
            path.write_text(f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<link rel="stylesheet" href="../style.css"></head><body class="reader">
<header class="reader-nav"><a href="../index.html#library">← 返回文档库</a><a href="{source_link(source)}">GitHub 原文 ↗</a></header>
<main class="paper"><p class="eyebrow">{escape(project)}</p><h1>{escape(title)}</h1>
<article>{render_markdown(source)}</article></main></body></html>""", encoding="utf-8")
            library.append({"title":title,"project":project,"summary":subtitle,"page":path.relative_to(SITE).as_posix(),
                            "source":source_link(source)})
    dump(SITE/"data/library.json", library)
    return len(library)


def column_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:json.dumps(v, ensure_ascii=False, separators=(",", ":")) if isinstance(v,(list,dict)) else v
                          for k,v in row.items()} for row in rows)


def pivot_metadata(shards):
    return [{"shard":i+1,"key":key,"value":value} for i,shard in enumerate(shards)
            for key,value in shard["fields"].items()]


def paired_rows(abc):
    return [{"comparison":name,"metric":metric,**entry}
            for name, metrics in abc["paired"].items() for metric,entry in metrics.items()]


def graph_data():
    reports=ONE/"reports"
    benchmark=load(reports/"benchmark.json")
    full_rows=read_lines(reports/"benchmark_details.jsonl")
    inventory=read_csv(reports/"tensor_inventory.csv")
    manifest=load(reports/"dataset_manifest.json")
    breakdown=load(reports/"model_size_breakdown.json")
    selections={name:load(ONE/"outputs"/f"expert_selection_{name}.json")
                for name in ("224E","mixed_192E","192E")}
    metrics_rows=[]
    for variant, result in benchmark.items():
        row={"variant":variant,"requests":result["cases"],"size_gb":result["deployment_bytes"]/1e9,
             "peak_vram_gib":result["resources"]["peak_device_mib"]/1024,
             "host_rss_gib":result["resources"]["peak_process_rss_bytes"]/1024**3,
             "perplexity":result["general_language"]["perplexity"]}
        for name, metric in result["metrics"].items():
            row[name]=metric["median"] if name in ("ttft_ms","prefill_tps","decode_tps") else metric["mean"]
            row[name+"_n"]=metric["n"]
        metrics_rows.append(row)
    assert len(full_rows)==1080 and len(inventory)==912 and len(metrics_rows)==6
    coverage=[]
    for n in (16,64,128):
        data=load(reports/f"profile-{n}/expert_coverage.json")
        for layer, fraction in enumerate(data["coverage_per_layer"]):
            coverage.append({"samples":n,"layer":layer,"coverage":fraction})
    sample_rows=[]
    for part in ("calibration","evaluation","supplemental","expanded"):
        sample_rows += [{"set":part,**row} for row in manifest[part]["samples"]]
    pareto=load(TWO/"outputs/metrics/08.json")
    direction=load(TWO/"outputs/metrics/03.json")
    archive = []
    raw = SITE/"data/tables"
    raw.mkdir(parents=True, exist_ok=True)

    def table(key, title, group, hint, rows, source):
        if not rows:
            return
        dump(raw/f"{key}.json", rows)
        column_rows(raw/f"{key}.csv", rows)
        columns=list(dict.fromkeys(k for row in rows for k in row))
        archive.append({"id":key,"title":title,"group":group,"hint":hint,"count":len(rows),"columns":columns,
                        "source":source_link(source),"json":f"data/tables/{key}.json","csv":f"data/tables/{key}.csv"})

    pruning="Qwen4 剪枝与部署"
    table("benchmark","A–F 模型指标",pruning,"含同硬件上的格式、工具调用、体积、显存和延迟。计数是有效分母。",metrics_rows,reports/"benchmark.json")
    table("requests","逐条评测 · 全部 1,080 条",pruning,"保留样本 ID、状态、计时和判分。原始第三方文本从许可来源取得。",full_rows,reports/"benchmark_details.jsonl")
    table("paired","配对差值和置信区间",pruning,"同一条样本的组间差异。改变对比顺序会改变差值符号。",paired_rows(load(reports/"benchmark_resources_and_pairs.json")),reports/"benchmark_resources_and_pairs.json")
    table("tensors","GGUF 张量清单",pruning,"数据分片、张量形状、量化、偏移、占用和真实专家轴。",inventory,reports/"tensor_inventory.csv")
    table("gguf-meta","GGUF 元数据和聊天模板",pruning,"按分片展开 GGUF 的键和值。大型模板可用行详情读取。",pivot_metadata(load(reports/"gguf_metadata.json")),reports/"gguf_metadata.json")
    table("breakdown","权重体积分解",pruning,"字节统计用于理解专家裁掉 25% 时完整部署为什么只缩小 15.2%。",
          [{"module":name,"bytes":size,"elements":breakdown["stored_elements"][name]}
           for name,size in breakdown["tensor_bytes"].items()],reports/"model_size_breakdown.json")
    table("coverage","逐层专家覆盖率",pruning,"比较 16 / 64 / 128 条校准在 40 个主干层观测到的专家比例。",coverage,reports/"expert_coverage.json")
    table("samples","校准、评测与扩展样本目录",pruning,"保留样本 ID、原始来源、拆分、任务及精确指纹。",sample_rows,reports/"dataset_manifest.json")
    table("dataset-sources","数据来源与许可",pruning,"复现脚本使用固定 revision、文件和校验信息。",manifest["sources"],reports/"dataset_manifest.json")
    for label, data in selections.items():
        rows=[{"layer":int(layer),**entry} for layer,chosen in data["layers"].items() for entry in chosen]
        table(f"experts-{label.lower()}","保留专家映射 · "+label,pruning,"原始 ID、剪后 ID 和选择分数逐层保留。MTP 的固定前缀无校准评分。",
              rows,ONE/"outputs"/f"expert_selection_{label}.json")
    ppl=[{"variant":g,**row} for g in benchmark for row in read_lines(reports/f"perplexity-{g}.jsonl")]
    table("perplexity","WikiText 逐段语言评分",pruning,"六个组在同一组文本上的困惑度输入项。",ppl,reports/"perplexity-A.jsonl")
    for label in ("mixed-224","mixed-192","task-192"):
        path=reports/"candidates"/label/"integrity.json"
        evidence=load(path)["verified"]
        rows = evidence if isinstance(evidence,list) else [{"tensor":key,**v} if isinstance(v,dict) else {"tensor":key,"status":v} for key,v in evidence.items()]
        table("integrity-"+label,"张量验证 · "+label,pruning,"物理剪枝后的内容对照及校验结果。",rows,path)

    rep_tables = {
        "shapes":"残差流张量形状","activations":"Hook 捕获与张量布局","direction":"样本量、噪声与方向误差",
        "projection":"向量投影与浮点误差","steering":"激活干预强度扫描","weight_maps":"玩具矩阵变换与秩",
        "kl":"温度、概率、交叉熵和 KL","trials":"35 次 Grid Search 记录","quantization":"INT4 / INT8 数值误差",
        "permissions":"模拟工具授权","benign_requests":"无害请求与误拒答"
    }
    for device, folder in (("CPU",TWO/"outputs/metrics"),("CUDA",TWO/"outputs/remote/metrics")):
        for name, title in rep_tables.items():
            path=folder/(name+".csv")
            table(f"{device.lower()}-{name}", title, f"表征工程 · {device}",
                  "随机初始化或合成数据实测。同名表可在 CPU 和 CUDA 组分别查看。",read_csv(path),path)

    profile=load(ONE/"outputs/profile-128.json")
    task_flow={}
    for task in ("extraction","tool","json","general"):
        matrix=[]
        for i in range(40):
            values=[sum(profile["groups"][f"{task}/{split}/{kind}"][i]["mass"][j]
                        for split in (0,1) for kind in ("input","output")) for j in range(256)]
            denom=sum(values)
            matrix.append([round(v/denom,7) if denom else 0 for v in values])
        task_flow[task]=matrix
    kept=[[entry["source"] for entry in selections["192E"]["layers"][str(i)]] for i in range(40)]
    dump(SITE/"data/dashboard.json",{
        "variants":metrics_rows,"tensors_by_type":dict(Counter(row["quantization"] for row in inventory)),
        "bytes_by_component":breakdown["tensor_bytes"],"coverage":coverage,
        "dataset_mix":{split:manifest[split]["counts"] for split in ("calibration","evaluation","supplemental","expanded")},
        "kept":kept,"flow":task_flow,"direction":direction["grid"],
        "pareto":pareto,"capability":load(TWO/"outputs/metrics/10.json")["historical_qwen"],
        "intervals":load(reports/"benchmark_resources_and_pairs.json")["paired"],
        "quant":load(TWO/"outputs/metrics/09.json")["quantized"]
    })
    dump(SITE/"data/archive.json", archive)
    gallery=[]
    for root,label in ((ONE,"Qwen4 剪枝"),(TWO,"表征工程")):
        images=sorted((root/("reports" if root==ONE else "outputs/figures")).glob("*.png"))
        for path in images:
            if path.stem=="lab-steering":
                continue
            path_rel=site_asset(path).relative_to(SITE).as_posix()
            gallery.append({"project":label,"file":path.stem,"url":path_rel,"raw":source_link(path)})
    dump(SITE/"data/gallery.json",gallery)
    return len(archive),len(gallery)


def copy_lab():
    target=SITE/"lab"
    target.mkdir(exist_ok=True)
    for name in ("index.html","styles.css","lab.js","metrics-data.js"):
        shutil.copyfile(TWO/"visualization"/name,target/name)
    js=target/"lab.js"
    source=js.read_text()
    source=source.replace('byId("lesson").href="../docs/"+docs[d[6]]+".md";',
                          'byId("lesson").href="../library/representation-docs-"+docs[d[6]]+".html";')
    js.write_text(source)
    html=target/"index.html"
    html.write_text(html.read_text().replace('href="../README.md">项目说明', 'href="../index.html#path">返回总览'))
    pdf=site_asset(TWO/"docs/representation-engineering-lab.pdf")
    dump(SITE/"data/links.json",{"book":pdf.relative_to(SITE).as_posix(),
                               "audit":"library/representation-docs-status.html"})


def main():
    total=make_library()
    tables,figures=graph_data()
    copy_lab()
    print(f"{total} HTML documents; {tables} searchable tables; {figures} figures; native 14-module viewer")


if __name__ == "__main__":
    main()
