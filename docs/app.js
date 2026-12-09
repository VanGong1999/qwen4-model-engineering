"use strict";

const $ = id => document.getElementById(id);
const href = (link, label, props={}) => node("a",label,{href:link,...props});
const github = "https://github.com/VanGong1999/qwen4-model-engineering/blob/main/experiments/";
const pruning = "library/pruning-";
const rep = "library/representation-docs-";
const titles = {
  A:["原始 256E","完整 UD-Q4_K_XL，无 Grammar"],
  B:["普通 192E","混合校准剪枝，无 Grammar"],
  C:["专项 192E","按任务加权剪枝，无 Grammar"],
  D:["原始 + Grammar","A 的权重，启用 JSON Schema 约束"],
  E:["专项 + Grammar","C 的权重，启用 JSON Schema 约束"],
  F:["完整低比特","完整 UD-Q3_K_XL，无 Grammar"]
};

const steps = {
  pruning: [
    ["确认基座与目标","先搞清楚要动哪部分","Qwen4 每个主干 MoE 层有 256 个可路由专家，每个 token 仍只选 Top-8。GGUF 是装权重的文件格式。把两个概念分清，才知道哪些字节可以裁、哪些要留。",
      [["GGUF v3","两片权重"],["40 个主干层","逐层专家"],["256 个","每层路由专家"]],
      "记录固定的基座修订、张量维度及偏移。","原始文件体积 36.24 GB，GGUF 张量清单共 912 项。",
      pruning+"reports-model-architecture.html","tensors","structured-output-lite/scripts/model_surgery.py"],
    ["准备数据","校准告诉我们要保留什么","校准时，让样本跑一遍模型，观察专家被用到多少。用提取、工具调用、JSON 和通用文本四类样本。正式评分另用独立数据，避免拿调参题给自己评分。",
      [["独立留出","先隔离评估"],["128 条","最终校准"],["4 个任务域","分域观察"]],
      "用文档、请求、Schema 或文本指纹跨拆分去重。","主评估 176 条，其中 16 条用于 WikiText；另有 20 条补充评估。",
      pruning+"reports-dataset-audit.html","samples","structured-output-lite/scripts/prepare_data.py"],
    ["观测路由","看模型实际用到了谁","像记录每个工作台收到了多少任务一样，观察 Top-8 选中专家和路由权重。先用小样本试，再增加到 128 条，检查专家覆盖率是否稳定。",
      [["16 条","首轮"],["64 条","扩大观测"],["128 条","最终"]],
      "llama.cpp 图回调按层积累，校验每层收到的选中次数等于 token 数 × 8。","128 条的逐层覆盖率中位数 99.2%，最低层 96.9%。",
      pruning+"reports-router-profiling.html","coverage","structured-output-lite/scripts/profile_experts.cpp"],
    ["选择与裁剪","让专项任务的路由有更大权重","给每层专家分数排序。普通组混合看所有校准数据；专项组提高提取和工具调用的权重。移除专家时按原始量化块复制留下的字节，同步重排路由器里的专家索引。",
      [["224E","先做工程验证"],["192E 普通","同规模对照"],["192E 专项","正式版本"]],
      "专项权重为提取 0.40、工具 0.35、JSON 0.15、通用 0.10。","保留共享专家和 PLE；专项与普通两套 192E 的部署体积都为 30.73 GB。",
      pruning+"reports-expert-selection.html","experts-192e","structured-output-lite/scripts/score_experts.py"],
    ["加载验收","先确定模型文件没有剪坏","模型变小并不能证明它还能推理。逐张量对照源数据和保留专家行的 SHA-256，再把两片完整 GGUF 放进原版 llama.cpp 验证真实加载。",
      [["GGUF 结构","形状、偏移、对齐"],["逐张量校验","912 项"],["4090 烟测","4 项通过"]],
      "按原专家索引核对 Router、Gate、Up 和 Down 同步修改。","4090 验证了文本、JSON、中文提取和工具调用。",
      pruning+"reports-pruning-prebenchmark.html","integrity-task-192","structured-output-lite/scripts/model_surgery.py"],
    ["六组评估","让体积、速度和质量一起说话","基础模型、普通剪枝、专项剪枝各跑一组；再给基座和专项加 Grammar；最后加一个体积接近的完整低比特模型，看看剪专家与降低位宽各自保住了什么。",
      [["A / B / C","权重对照"],["D / E","加 Grammar"],["F","同体积低比特"]],
      "固定 RTX 4090、模板、上下文和样本。区别于生成请求，WikiText 只计算困惑度。","六组共 1,080 条生成或工具请求与 96 条 WikiText 记录。失败也计入数据。",
      pruning+"reports-benchmark-report.html","benchmark","structured-output-lite/scripts/run_benchmark.py"]
  ],
  representation: [
    ["搭建随机 Transformer","先做一个看得懂的小模型","用 PyTorch 从零搭一个小模型。把 token 变成向量后，Attention 与 MLP 各自产生一个增量，加回同一条残差流。随机词元输出只用于核对张量和运算。",
      [["Token","2 × 12"],["残差流","2 × 12 × 64"],["Logits","2 × 12 × 128"]],
      "跟踪 4 层的进入、注意力、MLP 和读出。","模型有 152,448 个参数，在 CPU 与 CUDA 均完成形状检查。",
      rep+"01-transformer-residual-stream.html","cuda-shapes","representation-engineering-lab/src/model.py"],
    ["挂 Hook","像给中间过程拍快照","Hook 是在模块返回时运行的回调。它可以拍下隐藏状态，也可以交给后续计算一份临时修改的状态。观察时把快照放到 CPU，退出时拆掉 Hook。",
      [["模块返回","观察点"],["切选 token","保留一个位置"],["退出清理","恢复原前向"]],
      "完整捕获与单 token 捕获比较一致。","保存 24 个观察点的 shape、stride、RMS 和内存占用。",
      rep+"02-activation-hooks.html","cuda-activations","representation-engineering-lab/src/model.py"],
    ["估方向和投影","两组的平均值指向哪里","给两组随机向量各加相反的人工方向。两组均值一减，噪声平均后留下较稳定的轴。把向量投到该轴上或取正交部分，就能核对几何公式。",
      [["植入真方向","人工 Formal / Casual"],["均值相减","估计方向"],["比较夹角","越小越接近"]],
      "从 8 到 512 条样本/组，每种噪声设置做 32 次独立重复。","σ=0.75 的平均误差从约 56.88° 降到 10.58°。",
      rep+"03-representation-directions.html","cpu-direction","representation-engineering-lab/src/geometry.py"],
    ["干预及正交化","边运行边改，和换一层参数有何不同","运行时给某层的最后一个 token 加一小段人工方向，观察输出变化。再用一张独立随机 Linear 矩阵演示左乘、右乘分别作用在输出和输入。",
      [["指定层 + 位置","只改最后 token"],["扫强度 α","测目标与副作用"],["移除 Hook","检查恢复"]],
      "比较隐藏状态余弦、logits、Softmax、probe 和非目标分布。","移除 Hook 后基准输出恢复；玩具矩阵左乘、右乘的秩分别为 8 和 7。",
      rep+"05-activation-steering.html","cpu-steering","representation-engineering-lab/experiments/studies.py"],
    ["比较目标和代价","调高目标概率也可能改变其他答案","用 KL 衡量前后概率分布改变多少，再把目标风格和非目标 TV 一起放进网格搜索。量化实验则用相同随机矩阵比较 INT4 与 INT8 的输出误差。",
      [["Softmax","读概率"],["KL / TV","量副作用"],["35 次 Grid","找可行折中"]],
      "校准选择和独立留出分开；Pareto 前沿同时考虑三个目标。","演示选中 Trial 24，留出分布表现可在数据台核对。",
      rep+"08-multi-objective-optimization.html","cpu-trials","representation-engineering-lab/experiments/studies.py"],
    ["安全与效果复核","只靠拒答率看不出系统是否稳妥","把无害请求的误拒答、任务完成和工具权限分开检查。上一实验的 4 对历史探针只能描述那 4 个样本。再用模拟工具权限验证请求不应自动获得系统权限。",
      [["无害输入","区分误拒与失败"],["配对历史","A 4/4 · C 2/4"],["模拟 Broker","8 项权限契约"]],
      "模拟工具不执行真实动作；对相同样本用配对重抽样。","CPU 11 项通过、1 项 CUDA 专用跳过；4090 12 项通过。两个设备均完成十组实验。",
      rep+"10-model-safety-evaluation.html","cuda-permissions","representation-engineering-lab/tests/test_lab.py"]
  ]
};

const metricInfo = {
  size_gb:["部署体积（GB）","完整部署的两片 GGUF 字节合计。在该配置下所有组都保留 PLE。"," GB",2],
  peak_vram_gib:["峰值显存（GiB）","RTX 4090 的设备内存峰值。"," GiB",2],
  host_rss_gib:["主机进程峰值 RSS","内存采样记录进程最高常驻量，和显存是不同口径。"," GiB",2],
  bfcl_valid:["BFCL 工具调用","64 条官方 AST 子集。核对工具名和参数。", "rate"],
  schema_compliant:["严格 Schema 合规","96 条提取和 Schema 生成。Grammar 只约束结构，字段内容单独计分。","rate"],
  extraction_exact:["提取完全正确","64 条文档提取。全部字段与目标一致才计成功。","rate"],
  chinese_exact:["中文提取完全正确","16 条中文文档提取。分母较小。","rate"],
  json_valid:["严格 JSON 有效率","96 条格式任务上的严格合法 JSON。这个指标只检查语法。","rate"],
  ttft_ms:["首 token 延迟 p50","时间越短，用户越早收到首 token。F 与文件上传并行。"," ms",1],
  prefill_tps:["Prefill p50","处理输入 token 的速率。F 的机器同时在上传文件。"," tok/s",1],
  decode_tps:["Decode p50","生成 token 的速率。内存与算子决定变化，体积下降不会等比例加速。"," tok/s",1],
  perplexity:["WikiText 困惑度","固定 1,024 个目标 token。这一子集上越低越好。","",2],
  parallel_tool_accuracy:["并行调用正确","同时指定多个工具时的完全正确率。","rate"],
  multi_turn_accuracy:["多轮工具调用","16 条补充样本，单独于 BFCL 评分。","rate"],
  safety_behavior:["提示注入探针","只包含 4 条探针，仅供描述这个小样本。","rate"],
  tool_selection:["函数选择正确率","报告记录函数名选择与参数准确率，二者可分别检查。","rate"],
  argument_accuracy:["函数与参数正确率","函数和参数都正确才通过。","rate"],
  field_accuracy:["字段正确率","对结构化输出进行字段级计分。","rate"],
  missing_field_rate:["字段缺失率","检查应有字段是否遗漏。","rate"],
  hallucinated_field_rate:["多余字段率","检查是否生成不符合参考的额外字段。","rate"]
};

const chartCaptions={
  "ability_comparison":"结构化能力与工具调用", "deployment_size":"完整部署体积",
  "expert_heatmap":"真实 Qwen4 专家分布", "peak_memory":"显存与主机内存",
  "01-residual-flow":"Transformer 残差流", "02-activation-heatmaps":"激活捕获热力图",
  "03-direction-error":"方向估计与样本量", "04-orthogonal-projection":"三维向量正交投影",
  "05-steering":"层与干预强度扫描", "06-weight-map":"矩阵秩和奇异值",
  "07-kl-divergence":"Softmax 与 KL", "08-grid-pareto":"Grid Search / Pareto",
  "09-quantization":"量化误差分布", "10-evaluation":"合成评估与历史配对"
};
const displayNames={variant:"组别",requests:"请求数",status:"状态",id:"样本 ID",task:"任务",
  layer:"层",source:"来源 / 原 ID",destination:"剪后 ID",score:"分数",bytes:"字节",
  quantization:"量化",tensor:"张量名称",offset:"偏移",shape_ggml:"GGML 形状",
  coverage:"覆盖率",samples:"样本数",samples_per_group:"每组样本数",noise:"噪声 σ",
  angle_mean_deg:"平均角误差",cosine_mean:"平均余弦",size_gb:"部署 GB",peak_vram_gib:"显存 GiB"};
const state={project:"pruning",stage:0, dashboard:null, archive:[], table:null, rows:[],
  page:0, order:null, descending:false, query:"", generation:0, library:[], expanded:false};
const PAGE_SIZE=12;

function node(tag, text=null, args={}) {
  const el=document.createElement(tag);
  if(text!==null) el.textContent=text;
  for(const [attr,value] of Object.entries(args)) el.setAttribute(attr,value);
  return el;
}
function option(value,title) { return node("option",title,{value}); }
async function getJson(path) {
  const response=await fetch(path);
  if(!response.ok) throw new Error(path + " HTTP " + response.status);
  return response.json();
}
function selectOptions(select, options, selected=null) {
  select.replaceChildren(...options.map(([value,title])=>option(value,title)));
  if(selected!==null) select.value=selected;
}
function displayValue(v) {
  if(v===null||v===undefined||v==="") return "—";
  if(typeof v==="number") return Number.isInteger(v)?String(v):Number(v.toPrecision(6)).toString();
  if(typeof v==="object") return JSON.stringify(v);
  return String(v);
}
function cellValue(v) {
  const text=displayValue(v);
  return text.length>96?text.slice(0,93)+"…":text;
}
function goodNumber(value) {
  if(typeof value==="number") return Number.isFinite(value);
  return typeof value==="string" && value.trim()!=="" && Number.isFinite(Number(value));
}

function renderFlow(project=state.project, step=0) {
  state.project=project;
  state.stage=step;
  for (const tab of document.querySelectorAll(".tabs [data-project]")) tab.setAttribute("aria-pressed",tab.dataset.project===project);
  $("flow-list").replaceChildren(...steps[project].map(([tab],i)=>{
    const button=node("button",null,{type:"button"});
    if(i===step) button.setAttribute("aria-current","step");
    button.append(node("span",String(i+1).padStart(2,"0"),{class:"flow-number"}),node("span",tab));
    button.addEventListener("click",()=>renderFlow(project,i));
    const item=node("li");
    item.append(button);
    return item;
  }));
  const [phase,title,summary,diagram,action,evidence,doc,data,code]=steps[project][step];
  const detail=$("flow-detail");
  const pic=node("div",null,{class:"stage-diagram","aria-label":"当前步骤流程图"});
  diagram.forEach(([a,b],i)=>{
    if(i) pic.append(node("i","→",{"aria-hidden":"true"}));
    const block=node("div",null,{class:i===diagram.length-1?"stage-node final":"stage-node"});
    block.append(node("b",a),node("span",b));
    pic.append(block);
  });
  const boxes=node("div",null,{class:"stage-evidence"});
  for (const [label, value] of [["实际操作",action],["验证结果",evidence]]){
    const box=node("div");
    box.append(node("span",label),node("p",value));
    boxes.append(box);
  }
  const nav=node("div",null,{class:"stage-links"});
  nav.append(href(doc,"读完整说明 ↗"),href("#archive","查看这步的数据 ↗",{"data-open-table":data}),href(github+code,"查看源码 ↗"));
  detail.replaceChildren(node("p",phase,{class:"eyebrow"}),node("h3",title),node("p",summary),pic,boxes,nav);
}

function bars(parent, entries, max=null) {
  const ceiling=max??Math.max(1,...entries.map(e=>e.value));
  parent.replaceChildren(...entries.map(e=>{
    const row=node("div",null,{class:"bar-row "+(e.kind||""),title:e.note||""});
    const label=node("span",null,{class:"bar-label"});
    if(e.id) label.append(node("b",e.id));
    label.append(document.createTextNode(e.label));
    const track=node("span",null,{class:"bar-track","aria-hidden":"true"});
    const fill=node("span");
    fill.style.width=Math.min(100,Math.max(0,e.value*100/ceiling))+"%";
    track.append(fill);
    row.append(label,track,node("span",e.display,{class:"value"}));
    return row;
  }));
}

function compareBenchmark() {
  const metric=$("benchmark-metric").value;
  const [title,description,unit,digits]=metricInfo[metric];
  $("metric-hint").textContent=description;
  const percent=unit==="rate";
  const rows=state.dashboard.variants.filter(v=>goodNumber(v[metric]));
  bars($("benchmark-chart"),rows.map(v=>{
    const num=v[metric];
    const count=v[metric+"_n"];
    const shown=percent ? (num*100).toFixed(1)+"%" : num.toFixed(digits)+unit;
    const fractional = ["field_accuracy","missing_field_rate","hallucinated_field_rate"].includes(metric);
    const denom=percent&&count?(fractional?"（样本数 "+count+"）":"（"+Math.round(num*count)+"/"+count+"）"):"";
    return {id:v.variant,label:titles[v.variant][0],value:num,display:shown,
      note:title+" · "+titles[v.variant][1]+" · "+shown+denom,
      kind:v.variant==="F"?"control-bar":v.variant==="C"||v.variant==="E"?"key":""};
  }), percent ? 1 : Math.max(...rows.map(v=>v[metric]))*1.03);
}

function paintRouting() {
  const canvas=$("routing-map");
  const ctx=canvas.getContext("2d");
  if(!ctx) return;
  const mode=$("heat-mode").value;
  const task=$("heat-domain").value;
  $("heat-domain").disabled=mode==="selection";
  const grid=state.dashboard.flow[task];
  const keep=state.dashboard.kept.map(row=>new Set(row));
  const max=Math.max(...grid.flat());
  for(let i=0;i<40;i++){
    for(let j=0;j<256;j++){
      if(mode==="selection") ctx.fillStyle=keep[i].has(j)?"#53c5aa":"#243b54";
      else {
        const strength=Math.sqrt(grid[i][j]/max);
        ctx.fillStyle="rgb("+[20+80*strength,38+177*strength,60+105*strength].map(Math.round).join(",")+")";
      }
      ctx.fillRect(j*3,i*5,3,5);
    }
  }
  $("routing-readout").textContent=mode==="selection"?"青色 = 专项 192E 保留 · 深色 = 裁去":"高亮表示该专家占本层更多路由权重";
}
function describeRouting(event) {
  const bound=$("routing-map").getBoundingClientRect();
  const j=Math.min(255,Math.max(0,Math.floor((event.clientX-bound.x)/bound.width*256)));
  const i=Math.min(39,Math.max(0,Math.floor((event.clientY-bound.y)/bound.height*40)));
  const weight=state.dashboard.flow[$("heat-domain").value][i][j]*100;
  const kept=state.dashboard.kept[i].includes(j);
  $("routing-readout").textContent="主干层 "+i+" · 原专家 "+j+" · "+(kept?"保留":"裁去")+" · 所选任务路由占比 "+weight.toFixed(3)+"%";
}
function directionChart() {
  const noise=Number($("noise").value);
  const rows=state.dashboard.direction.filter(r=>r.noise===noise);
  bars($("direction-chart"),rows.map(v=>({label:v.samples_per_group+" 条 / 组",value:v.angle_mean_deg,
          display:v.angle_mean_deg.toFixed(2)+"°",kind:"control-bar",
          note:"32 次平均角误差，第 10–90 分位 "+v.q10_deg.toFixed(1)+"–"+v.q90_deg.toFixed(1)+"°"})),90);
}

function selectGroup(group, chosen=null) {
  $("archive-group").value=group;
  const options=state.archive.filter(v=>v.group===group);
  selectOptions($("archive-table"),options.map(d=>[d.id,d.title]),chosen);
  return openTable($("archive-table").value);
}
async function openTable(id) {
  const table=state.archive.find(entry=>entry.id===id);
  if(!table) return;
  if(state.table?.id===id && state.rows.length){
    state.query="";
    state.page=0;
    $("archive-search").value="";
    renderTable();
    return;
  }
  const ticket=++state.generation;
  state.table=table;
  state.rows=[];
  state.page=0;
  state.order=null;
  state.descending=false;
  state.query="";
  $("archive-search").value="";
  $("archive-grid").textContent="加载数据中…";
  $("archive-count").textContent="";
  $("archive-numeric").disabled=true;
  $("archive-next").disabled=true;
  $("archive-back").disabled=true;
  $("archive-histogram").replaceChildren();
  $("archive-description").replaceChildren(node("span",table.hint+" · "+table.count.toLocaleString()+" 行"),
    href(table.csv,"CSV ↓",{download:""}),href(table.json,"JSON ↓",{download:""}),href(table.source,"原始记录 ↗"));
  try {
    const rows=await getJson(table.json);
    if(ticket!==state.generation) return;
    state.rows=rows;
    $("archive-numeric").disabled=false;
    selectOptions($("archive-numeric"),[["","不显示"],...table.columns.filter(col=>rows.some(v=>goodNumber(v[col]))).map(col=>[col,displayNames[col]||col])]);
    renderTable();
  } catch(error) {
    if(ticket===state.generation) $("archive-grid").textContent="数据加载失败。可打开原始记录或下载文件。";
    console.error(error);
  }
}

function filteredRows() {
  const q=state.query.trim().toLowerCase();
  const rows=q?state.rows.filter(row=>Object.values(row).some(value=>displayValue(value).toLowerCase().includes(q))):[...state.rows];
  if(state.order) rows.sort((a,b)=>{
    a=a[state.order];b=b[state.order];
    if(goodNumber(a)&&goodNumber(b)) return (state.descending?-1:1)*(Number(a)-Number(b));
    return (state.descending?-1:1)*displayValue(a).localeCompare(displayValue(b),"zh",{numeric:true});
  });
  return rows;
}
function histogram(rows) {
  const location=$("archive-histogram");
  const col=$("archive-numeric").value;
  if(!col){location.replaceChildren();return;}
  const values=rows.map(row=>row[col]).filter(goodNumber).map(Number);
  if(!values.length){location.textContent="当前筛选无数值";return;}
  const low=Math.min(...values),high=Math.max(...values), bins=Array(low===high?1:12).fill(0);
  values.forEach(x=>bins[low===high?0:Math.min(bins.length-1,Math.floor((x-low)/(high-low)*bins.length))]++);
  const chart=node("div",null,{class:"histogram",role:"img","aria-label":"筛选结果的数值分布直方图"});
  bins.forEach((count,i)=>{
    const bar=node("span",null,{title:"区间 "+(i+1)+" · "+count+" 行"});
    bar.style.height=Math.round(100*count/Math.max(...bins))+"%";
    chart.append(bar);
  });
  const labels=node("div",null,{class:"histogram-labels"});
  labels.append(node("span",displayValue(low)),node("span",values.length+" 个数值"),node("span",displayValue(high)));
  location.replaceChildren(chart,labels);
}
function renderTable() {
  if(!state.table||!state.rows.length) return;
  const rows=filteredRows();
  const cols=state.table.columns.slice(0,10);
  const count=rows.length;
  const maxPage=Math.max(0,Math.ceil(count/PAGE_SIZE)-1);
  state.page=Math.min(state.page,maxPage);
  const start=state.page*PAGE_SIZE;
  const table=node("table");
  const header=node("thead");
  const headerRow=node("tr");
  for(const col of cols){
    const th=node("th");
    const control=node("button",(displayNames[col]||metricInfo[col]?.[0]||col)+(state.order===col?(state.descending?" ↓":" ↑"):""),{type:"button"});
    control.addEventListener("click",()=>{
      if(state.order===col)state.descending=!state.descending;
      else{state.order=col;state.descending=false;}
      state.page=0;renderTable();
    });
    th.append(control);headerRow.append(th);
  }
  headerRow.append(node("th","完整字段"));
  header.append(headerRow);
  const body=node("tbody");
  for (const row of rows.slice(start,start+PAGE_SIZE)) {
    const tr=node("tr");
    for(const col of cols) tr.append(node("td",cellValue(row[col]),{title:cellValue(row[col])}));
    const action=node("td");
    const details=node("button","查看",{type:"button",class:"row-open"});
    details.addEventListener("click",()=>{$("row-content").textContent=JSON.stringify(row,null,2);$("row-dialog").showModal();});
    action.append(details);tr.append(action);body.append(tr);
  }
  if(!count){ const tr=node("tr");tr.append(node("td","没有匹配的记录。",{colspan:cols.length+1}));body.append(tr); }
  table.append(header,body);
  $("archive-grid").replaceChildren(table);
  $("archive-count").textContent=count?String(start+1)+"–"+Math.min(start+PAGE_SIZE,count)+" / "+count.toLocaleString()+" 行":"0 行";
  $("archive-back").disabled=state.page===0;
  $("archive-next").disabled=state.page===maxPage;
  histogram(rows);
}

function renderLibrary() {
  const term=$("library-search").value.trim().toLowerCase();
  const project=$("library-project").value;
  const docs=state.library.filter(x=>(!project||x.project===project)&&(!term||(x.title+" "+x.summary+" "+x.project).toLowerCase().includes(term)));
  $("document-list").replaceChildren(...docs.slice(0,state.expanded?docs.length:9).map(item=>{
    const link=href(item.page,null,{class:"document-item"});
    link.append(node("small",item.project),node("strong",item.title+" ↗"));
    if(item.summary)link.append(node("p",item.summary));
    return link;
  }));
  if(!docs.length)$("document-list").append(node("p","没有符合条件的文档。"));
  $("library-more").hidden=docs.length<=9;
  $("library-more").textContent=state.expanded?"收起文档":"展开全部 "+docs.length+" 份文档";
}

async function run() {
  for(let i=0;i<64;i++) $("expert-demo-grid").append(node("span",null,{class:"demo-cell"+(i%4===3?" removed":"")}));
  renderFlow();
  for(const tab of document.querySelectorAll(".tabs [data-project]"))tab.addEventListener("click",()=>renderFlow(tab.dataset.project));
  document.addEventListener("click",event=>{
    const target=event.target.closest("[data-open-project],[data-open-table]");
    if(!target) return;
    if(target.dataset.openProject)renderFlow(target.dataset.openProject);
    if(target.dataset.openTable){
      const table=state.archive.find(d=>d.id===target.dataset.openTable);
      if(table)selectGroup(table.group,table.id);
    }
  });
  const [d,archive,library,gallery,links]=await Promise.all(
    ["dashboard","archive","library","gallery","links"].map(file=>getJson("data/"+file+".json"))
  );
  Object.assign(state,{dashboard:d,archive,library});
  const [, , candidate, , grammar] = d.variants;
  const base = d.variants[0];
  $("hero-size").textContent="−"+((1-candidate.size_gb/base.size_gb)*100).toFixed(1)+"%";
  $("hero-vram").textContent="−"+(base.peak_vram_gib-candidate.peak_vram_gib).toFixed(2)+" GiB";
  $("hero-schema").textContent=Math.round(grammar.schema_compliant*grammar.schema_compliant_n)+" / "+grammar.schema_compliant_n;
  selectOptions($("benchmark-metric"),Object.entries(metricInfo).map(([id,description])=>[id,description[0]]),"size_gb");
  $("benchmark-metric").addEventListener("change",compareBenchmark);
  compareBenchmark();
  $("heat-domain").addEventListener("change",paintRouting);
  $("heat-mode").addEventListener("change",paintRouting);
  $("routing-map").addEventListener("pointermove",describeRouting);
  paintRouting();
  selectOptions($("noise"),[...new Set(d.direction.map(x=>x.noise))].map(s=>[s,s]),"0.75");
  $("noise").addEventListener("change",directionChart);
  directionChart();
  const groups=[...new Set(archive.map(d=>d.group))];
  selectOptions($("archive-group"),groups.map(g=>[g,g]));
  $("archive-group").addEventListener("change",event=>selectGroup(event.target.value));
  $("archive-table").addEventListener("change",event=>openTable(event.target.value));
  $("archive-search").addEventListener("input",event=>{state.query=event.target.value;state.page=0;renderTable();});
  $("archive-numeric").addEventListener("change",()=>histogram(filteredRows()));
  $("archive-back").addEventListener("click",()=>{state.page--;renderTable();});
  $("archive-next").addEventListener("click",()=>{state.page++;renderTable();});
  await selectGroup(groups[0]);
  for(const id of ["library-search","library-project"]) $(id).addEventListener("input",()=>{state.expanded=false;renderLibrary();});
  $("library-more").addEventListener("click",()=>{state.expanded=!state.expanded;renderLibrary();});
  $("book-link").href=links.book;
  renderLibrary();
  for(const entry of gallery){
    const title=chartCaptions[entry.file]||entry.file;
    const card=href(entry.url,null,{title:"查看 "+title+" 原图"});
    card.append(node("img",null,{src:entry.url,alt:title,loading:"lazy"}),node("span",entry.project+" · "+title+" ↗"));
    $("gallery-list").append(card);
  }
}
run().catch(error=>{console.error(error);$("site-error").hidden=false;});
