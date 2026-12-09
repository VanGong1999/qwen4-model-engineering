"use strict";

const byId = id => document.getElementById(id);
const data = window.LAB_MEASUREMENTS;
const svgNS = "http://www.w3.org/2000/svg";
const colors = ["#71e5d1", "#ffae73", "#b6a8fa", "#7eb5fa"];
const fmt = (x, digits=3) => typeof x === "number" ? (x !== 0 && Math.abs(x)<0.001 ? x.toExponential(2) : x.toFixed(digits)) : String(x);
const docs = [
  "01-transformer-residual-stream", "02-activation-hooks", "03-representation-directions",
  "04-vector-projection", "05-activation-steering", "06-weight-orthogonalization",
  "07-kl-divergence", "08-multi-objective-optimization", "09-gguf-and-quantization", "10-model-safety-evaluation"
];
const descriptions = [
  ["残差流", "查看 Embedding、Attention、MLP 和 LM Head 在同一次前向中的顺序。", "R′ = R + f(LN(R))", "每一条支路产出与残差相同形状的增量。最后的 LM Head 才改变最后一维。", "R [2, 12, 64] → logits [2, 12, 128]", "return self.resid_post(middle + self.mlp(self.norm2(middle)))", 0],
  ["Activation Hook", "选择观察点和 token，色块使用实际捕获张量。", "snapshot = H[b, t, :]", "Hook 在模块返回时收到 output。CPU 快照复制避免共享存储和长时间占用显存。", "H [2, 12, D]；单批次热力图 [T, D]", "module.register_forward_hook(capture)", 1],
  ["高维二维投影", "用实测 PCA 坐标观察两组合成隐藏状态的重叠。", "Z = (X − μ) V₂ᵀ", "64 维坐标经 PCA 压缩。转动视图会改变坐标表示，两点的二维距离相同。", "X [256, 64] → Z [256, 2]", "axes, variance = pca(torch.cat([f, c]))", 2],
  ["Difference of Means", "比较每组样本数与噪声，观察估计方向相对已知方向的误差。", "d̂ = (μformal − μcasual) / ‖μformal − μcasual‖₂", "每个点汇总 32 次独立合成试验，10% 与 90% 分位数描述重复波动。", "[32, n, 64] → [32, 64]", "estimated = difference_of_means(formal, casual)", 2],
  ["Cosine Similarity", "调节两条向量的角度和长度，观察余弦的符号及尺度不变性。", "cos θ = (u·v) / (‖u‖₂ ‖v‖₂)", "两向量均非零时，余弦只取决于夹角。角度由 arccos 恢复。", "u [2], v [2] → 标量", "F.cosine_similarity(state, initial)", 3],
  ["Orthogonal Projection", "调节原向量和目标轴，分解平行与正交分量。", "x∥ = (x·û)û   |   x⊥ = x − x∥", "图上的虚线把 x 的末端连到平行分量末端。正交点积和勾股误差应接近零。", "x [2]，P⊥ [2, 2]", "parallel, perpendicular = project(x, direction)", 3],
  ["Activation Steering", "在随机模型上切换层与 α，比较人工 probe 和非目标概率变化。", "h′ = h + αu", "α=0 是对照。干预最后一个 token 的残差位置，后续层和归一化改变传递效果。", "h [B, D] → logits [B, V]", "change[:, -1] += alpha * d", 4],
  ["矩阵正交变换", "查看独立玩具线性层的奇异值及输出投影。", "W′ = Pout W  或  W′ = W Pin", "左乘去除指定输出坐标，右乘使输入轴对线性部分失效。Bias 的处理随定义变化。", "W [12, 8]，Pout [12, 12]，Pin [8, 8]", "left @ weight  |  weight @ right", 5],
  ["Softmax 分布", "用实测网格切换温度和扰动，比较同一组 logits 的两份概率。", "pᵢ = exp(zᵢ/T) / Σⱼ exp(zⱼ/T)", "温度越高，同一组有限 logits 的分布越平滑。条形图显示精确到实验记录的值。", "z [4] → p [4]", "p, q = (reference / t).softmax(-1), (changed / t).softmax(-1)", 6],
  ["KL Divergence", "切换方向与温度，查看散度对干预强度的响应。", "KL(P‖Q) = Σ pᵢ(log pᵢ − log qᵢ)", "顺序决定权重由哪份分布给出。正向与反向曲线一般不同。", "logits [4] → KL 标量（nats）", "log_p = F.log_softmax(reference / temperature, dim=-1)", 6],
  ["Grid Search", "按顺序重放 35 个实际计算的 Trial，可暂停并查看任一配置。", "α, λ ∈ 网格；逐点打分", "每个参数组合同时记录风格分数、KL 和非目标 TV，再在阈值约束下选择。", "35 个 trial × 3 个目标", "trials.append({**config, **score(...)})", 7],
  ["Pareto Frontier", "调节约束阈值，查看三目标非支配点的二维投影。", "a ≺ b ⇔ 各目标不差，至少一项更优", "橙色描边是三目标 Pareto 点。横纵轴只显示 KL 与风格，所以有些描边点看似重叠。", "[35, 3] → 非支配索引", "pareto_indices([(-style, kl, tv), ...])", 7],
  ["INT4 与 INT8", "选择量化位宽和误差样本数，比较分块舍入误差。", "s = max|w| / (2ᵇ⁻¹ − 1)；ŵ = s·round(w/s)", "每块独立 scale。图中的代码使用 int8 容器来模拟低位宽，GGUF 的实际打包另见文档。", "W [32, 64] → scales [64, 1]", "codes = (blocks / denominator).round().clamp(-max_int, max_int)", 8],
  ["模型安全与通用能力", "查看合成误拒答数据、模拟权限检查及历史 Qwen 配对证据。", "误拒答率 = 拒绝的无害请求 / 无害请求", "历史结果来自先前项目的同一批 4 条探针。合成分组和权限 broker 用来演示评估契约。", "历史 A/C [4]；模拟工具 8 项", "delta, interval = paired_bootstrap(A, C, generator)", 9]
];
const terms = {
  "残差流": "贯穿层间的表征张量，Attention 和 MLP 将增量写入。",
  "Hook": "模块调用过程中触发的回调，可读取或替换该次输出。",
  "PCA": "中心化数据中寻找方差最大的正交坐标轴。轴的符号任意。",
  "TV": "Total Variation，两份离散概率分布绝对差和的一半。",
  "KL": "有方向的相对熵，日志底为 e 时单位为 nats。",
  "Pareto": "无法在改善一个目标的同时维持其他目标不变或更好的点集。",
  "GGUF": "包含模型元数据、张量布局及量化字节的二进制容器。"
};
let moduleIndex = 0;
let measurements = data.cpu ?? Object.values(data)[0];
let state = {};
let timer = null;

function element(tag, attrs, parent) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (parent) parent.append(node);
  return node;
}
function text(svg, x, y, content, anchor="middle") {
  const node = element("text", {x,y,"text-anchor":anchor}, svg);
  node.textContent = content;
  return node;
}
function tip(node, content) {
  element("title", {}, node).textContent = content;
}
function line(svg, x1, y1, x2, y2, attrs={}) {
  return element("line", {x1,y1,x2,y2,...attrs}, svg);
}
function createChart(title) {
  const svg = element("svg", {viewBox:"0 0 720 360",role:"img","aria-label":title});
  byId("chart").replaceChildren(svg);
  return svg;
}
function metric(items) {
  byId("readout").replaceChildren(...items.map(([label,value]) => {
    const block = document.createElement("div");
    block.className = "metric";
    const name = document.createElement("span");
    name.textContent = label;
    const content = document.createElement("b");
    content.textContent = value;
    block.append(name, content);
    return block;
  }));
}
function select(key, label, items, value=items[0][0]) {
  const group=document.createElement("label");
  group.append(label);
  const menu=document.createElement("select");
  for (const [id,name] of items) {const item=new Option(name,id);menu.add(item);}
  menu.value=value;
  state[key]=menu.value;
  menu.addEventListener("change",()=>{state[key]=menu.value;draw();});
  group.append(menu);
  byId("controls").append(group);
  return menu;
}
function slider(key,label,min,max,value,step=1) {
  const group=document.createElement("label");
  group.append(label);
  const field=document.createElement("input");
  Object.assign(field,{type:"range",min,max,step,value});
  const result=document.createElement("output");
  const update=()=>{state[key]=Number(field.value);result.value=field.value;};
  field.addEventListener("input",()=>{update();draw();});
  update();
  group.append(field,result);
  byId("controls").append(group);
  return field;
}
function play(field) {
  const button=document.createElement("button");
  button.textContent="播放";
  button.onclick=()=>{
    if (timer) {clearInterval(timer);timer=null;button.textContent="播放";return;}
    button.textContent="暂停";
    timer=setInterval(()=>{
      const value=Number(field.value)+1;
      if (value>Number(field.max)) {clearInterval(timer);timer=null;button.textContent="播放";return;}
      field.value=value;
      field.dispatchEvent(new Event("input"));
    },520);
    if (field.value===field.max) {field.value=field.min;field.dispatchEvent(new Event("input"));}
  };
  byId("controls").append(button);
}
function axis(svg, rx, ry, xlabel, ylabel) {
  const [minX,maxX]=rx, [minY,maxY]=ry;
  const x=v=>68+(v-minX)*604/(maxX-minX);
  const y=v=>306-(v-minY)*270/(maxY-minY);
  for (let i=0;i<=4;i++) {
    const core=i/4;
    const vx=minX+(maxX-minX)*core,vy=minY+(maxY-minY)*core;
    line(svg,x(vx),36,x(vx),306,{class:"minor"});
    line(svg,68,y(vy),672,y(vy),{class:"minor"});
    text(svg,x(vx),325,fmt(vx,2));text(svg,61,y(vy)+4,fmt(vy,2),"end");
  }
  line(svg,68,306,672,306,{class:"axis"});line(svg,68,36,68,306,{class:"axis"});
  text(svg,370,347,xlabel);text(svg,68,22,ylabel,"start");
  return {x,y};
}
function points(svg, xy, transform, color=colors[0], drawLine=false) {
  if (drawLine) element("polyline",{points:xy.map(([x,y])=>transform.x(x)+","+transform.y(y)).join(" "),class:"line",style:"stroke:"+color},svg);
  for (const [x,y,label] of xy) {
    const dot=element("circle",{cx:transform.x(x),cy:transform.y(y),r:4,class:"point",style:"fill:"+color},svg);
    tip(dot,label ?? fmt(x)+", "+fmt(y));
  }
}
function bars(svg, labels, series, limit=1) {
  const tr=axis(svg,[0,labels.length],[0,limit],"","值");
  const dx=604/labels.length;
  for (const [i,label] of labels.entries()) {
    text(svg,tr.x(i+.5),347,label);
    series.forEach((set,j)=>{
      const value=set[i], width=Math.min(50,dx/(series.length+1));
      const x=tr.x(i+.5)+(j-(series.length-1)/2)*width-width*.46;
      const bar=element("rect",{x,y:tr.y(value),width:width*.90,height:Math.max(0,306-tr.y(value)),rx:3,fill:colors[j]},svg);
      tip(bar,label+" · "+fmt(value));
    });
  }
}
function vec(svg, angle, input, second=null) {
  const tr=axis(svg,[-604/270*4,604/270*4],[-4,4],"x₁","x₂");
  line(svg,tr.x(0),36,tr.x(0),306,{class:"axis"});
  line(svg,68,tr.y(0),672,tr.y(0),{class:"axis"});
  const v=[Math.cos(angle),Math.sin(angle)];
  line(svg,tr.x(-4*v[0]),tr.y(-4*v[1]),tr.x(4*v[0]),tr.y(4*v[1]),{class:"minor","stroke-dasharray":"4 4"});
  function arrow(head,color,tag) {
    const path=line(svg,tr.x(0),tr.y(0),tr.x(head[0]),tr.y(head[1]),{class:"line",style:"stroke:"+color});
    tip(path,tag+" = "+head.map(n=>fmt(n)).join(", "));
    element("circle",{cx:tr.x(head[0]),cy:tr.y(head[1]),r:5,fill:color},svg);
    text(svg,tr.x(head[0])+9,tr.y(head[1])-7,tag,"start");
  }
  arrow(input,colors[0],"x");
  if (second===null) arrow(v,colors[1],"û");
  else {
    arrow(second,colors[1],"x∥");
    line(svg,tr.x(second[0]),tr.y(second[1]),tr.x(input[0]),tr.y(input[1]),{class:"alternate","stroke-dasharray":"5 5"});
  }
}
function flow(svg,labels,active,trace) {
  for (const [i,label] of labels.entries()) {
    const x=20+i*139;
    if (i) line(svg,x-24,137,x,137,{class:i<=active?"active-flow":"axis"});
    const box=element("rect",{x,y:106,width:114,height:62,rx:9,class:i===active?"selected":"node"},svg);
    tip(box,trace[i]);
    text(svg,x+57,133,label);text(svg,x+57,153,trace[i]);
  }
  text(svg,360,223,"当前观察点");
  text(svg,360,254,labels[active]+"  "+trace[active]);
}
function readModule() {
  const d=descriptions[moduleIndex];
  byId("module-title").textContent=d[0];
  byId("module-description").textContent=d[1];
  byId("formula").textContent=d[2];
  byId("explanation").textContent=d[3];
  byId("shape").textContent=d[4];
  byId("snippet").textContent=d[5];
  byId("lesson").href="../library/representation-docs-"+docs[d[6]]+".html";
  const simulation=[4,5].includes(moduleIndex);
  const badge=byId("source-label");
  badge.textContent=simulation?"教学模拟 · 浏览器计算":"实测数据 · 合成实验";
  if (moduleIndex===13 && state.source==="history") badge.textContent="历史数据 · StructuredOutput-Lite";
  if (moduleIndex===13 && state.source==="permissions") badge.textContent="实测数据 · 模拟工具权限";
  badge.classList.toggle("sim",simulation);
}
function setup(index) {
  if (timer) {clearInterval(timer);timer=null;}
  moduleIndex=index;
  state={};
  const tracking=byId("navigation").querySelectorAll("button");
  tracking.forEach((b,i)=>i===index?b.setAttribute("aria-current","page"):b.removeAttribute("aria-current"));
  byId("controls").replaceChildren();
  const r=measurements;
  const pairs=(items,prefix="")=>items.map(x=>[String(x),prefix+x]);
  switch(index) {
    case 0:
      select("layer","层",pairs([0,1,2,3],"Block "));
      play(slider("step","前向阶段",0,4,0));break;
    case 1:
      select("hook","观察点",Object.keys(r["02"].heatmaps).map(n=>[n,n]));
      slider("token","高亮 token",0,11,11);
      slider("channels","显示通道",8,128,64,8);break;
    case 2:
      slider("rotation","旋转角度",0,180,0,5);
      select("class","样本组",[["all","两组"],["formal","Formal"],["casual","Casual"]]);break;
    case 3:
      select("noise","噪声 σ",pairs([.25,.75,1.5,3]),"0.75");
      slider("n","组内样本档位",0,3,2);break;
    case 4:
      slider("angle","角度 °",0,180,45);
      slider("length","x 长度",.25,3.5,2.2,.05);break;
    case 5:
      slider("angle","轴角度 °",0,180,30);
      slider("x","x₁",-3.5,3.5,2.6,.1);slider("y","x₂",-3.5,3.5,2,.1);break;
    case 6:
      select("layer","Hook 层",pairs([0,1,3]));
      select("style","纵轴",[["style_probe_probability","风格 probe"],["hidden_l2_change","隐藏状态 L2"],["hidden_cosine","余弦"],["logits_rms_change","Logits RMS"],["probability_total_variation","Softmax TV"],["non_target_conditional_tv","非目标 TV"]]);
      slider("alpha","α 档位",0,6,3);break;
    case 7:
      select("variant","变换",[["output_left","输出左乘"],["input_right","输入右乘"]]);
      slider("count","显示奇异值",2,8,8);break;
    case 8: case 9:
      select("temperature","温度 T",pairs([.5,1,2,4]),"1");
      slider("alpha","α 档位",0,6,4);
      if(index===9)select("side","曲线",[["both","双向"],["forward","KL(P‖Q)"],["reverse","KL(Q‖P)"]]);break;
    case 10:
      play(slider("trial","已查看 Trial",0,34,0));break;
    case 11:
      slider("budget","KL 上限",0,1.2,.2,.01);
      slider("tv","TV 上限",0,.48,.10,.01);break;
    case 12:
      select("bits","位宽",pairs([4,8],"INT"));
      slider("count","误差样本数",16,256,128,16);break;
    case 13:
      select("source","评估证据",[["benign","合成无害请求"],["permissions","模拟工具权限"],...(r["10"].historical_qwen?[["history","历史 Qwen 成对探针"]]:[])]);
      select("split","数据拆分",Object.keys(r["10"].simulated_benign_splits).map(n=>[n,n]));break;
  }
  draw();
}
function draw() {
  readModule();
  const svg=createChart(descriptions[moduleIndex][0]),r=measurements;
  switch(moduleIndex) {
    case 0: {
      const prefix="blocks."+state.layer+".";
      const stages=["embedding",prefix+"attention",prefix+"resid_mid",prefix+"resid_post","logits"];
      flow(svg,["Embedding","Attention","Residual mid","MLP + add","LM Head"],state.step,
           stages.map(s=>r["01"].observation_shapes[s].join("×")));
      metric([["当前观察点",stages[state.step]],["RMS",fmt(r["02"].activation[stages[state.step]].rms)],["参数",r["01"].parameters]]);
      break;
    }
    case 1: {
      const map=r["02"].heatmaps[state.hook];
      const columns=Math.min(map[0].length,state.channels);
      const w=607/columns,h=22;
      const limit=Math.max(...map.flat().map(Math.abs))||1;
      text(svg,72,30,"Token × Channel · 色阶 ±"+fmt(limit),"start");
      map.forEach((row,i)=>row.slice(0,columns).forEach((v,j)=>{
        const weight=Math.abs(v)/limit;
        const cell=element("rect",{x:72+j*w,y:45+i*h,width:w+.15,height:h-.4,fill:v>=0?"rgb("+[20+95*weight,42+180*weight,60+139*weight].map(Math.round)+")":"rgb("+[20+203*weight,42+65*weight,60+15*weight].map(Math.round)+")"},svg);
        tip(cell,"token "+i+" / channel "+j+" = "+fmt(v,5));
      }));
      element("rect",{x:72,y:45+state.token*h,width:607,height:h,fill:"none",stroke:"white","stroke-width":1.8},svg);
      const snapshot=r["02"].activation[state.hook];
      metric([["选择 token",state.token],["完整 shape",snapshot.shape.join("×")],["Stride",snapshot.stride.join(", ")],["Hook 清理",r["02"].cleanup?"通过":"未验证"]]);
      break;
    }
    case 2: {
      const a=state.rotation*Math.PI/180;
      const rotate=([x,y])=>[x*Math.cos(a)-y*Math.sin(a),x*Math.sin(a)+y*Math.cos(a)];
      const f=r["03"].pca_formal_2d.map(rotate),c=r["03"].pca_casual_2d.map(rotate);
      const radius=Math.max(2,...[...f,...c].flat().map(Math.abs))*1.07;
      const tr=axis(svg,[-radius,radius],[-radius,radius],"旋转后的 PCA 1","旋转后的 PCA 2");
      if(state.class!=="casual") points(svg,f,tr);
      if(state.class!=="formal") points(svg,c,tr,colors[1]);
      metric([["原始维度","64"],["画面样本数",state.class==="all"?64:32],["前两个轴方差比例",r["03"].pca_top_variance_ratio.map(v=>fmt(v*100,1)+"%").join(", ")]]);
      break;
    }
    case 3: {
      const rows=r["03"].grid.filter(x=>x.noise===Number(state.noise));
      const tr=axis(svg,[0,3],[0,Math.max(10,...rows.map(x=>x.q90_deg))*1.1],"样本档位 8 → 512","平均角误差 °");
      rows.forEach((row,i)=>line(svg,tr.x(i),tr.y(row.q10_deg),tr.x(i),tr.y(row.q90_deg),{class:"alternate"}));
      points(svg,rows.map((row,i)=>[i,row.angle_mean_deg,row.samples_per_group+" 条/组"]),tr,colors[0],true);
      const v=rows[state.n];
      element("circle",{cx:tr.x(state.n),cy:tr.y(v.angle_mean_deg),r:8,class:"point front"},svg);
      metric([["每组样本",v.samples_per_group],["平均余弦",fmt(v.cosine_mean)],["角误差",fmt(v.angle_mean_deg)+"°"],["独立重复",v.trials]]);
      break;
    }
    case 4: case 5: {
      const a=state.angle*Math.PI/180;
      if(moduleIndex===4) {
        vec(svg,a,[state.length,0]);
        metric([["夹角",state.angle+"°"],["余弦",fmt(Math.cos(a))],["点积",fmt(state.length*Math.cos(a))]]);
      } else {
        const ux=Math.cos(a),uy=Math.sin(a),s=state.x*ux+state.y*uy,p=[s*ux,s*uy];
        vec(svg,a,[state.x,state.y],p);
        const ox=state.x-p[0],oy=state.y-p[1];
        metric([["‖x‖₂",fmt(Math.hypot(state.x,state.y))],["‖x⊥‖₂",fmt(Math.hypot(ox,oy))],["x⊥·û",fmt(ox*ux+oy*uy)],["勾股误差",fmt(Math.abs(state.x**2+state.y**2-s*s-ox**2-oy**2))]]);
      }
      break;
    }
    case 6: {
      const rows=r["05"].sweep.filter(v=>v.layer===Number(state.layer)), key=state.style;
      const low=Math.min(0,...rows.map(v=>v[key])),high=Math.max(.01,...rows.map(v=>v[key]))*1.07;
      const tr=axis(svg,[-4,4],[low,high],"α",byId("controls").querySelectorAll("select")[1].selectedOptions[0].text);
      points(svg,rows.map(v=>[v.alpha,v[key]]),tr,colors[0],true);
      const chosen=rows[state.alpha];
      element("circle",{cx:tr.x(chosen.alpha),cy:tr.y(chosen[key]),r:8,class:"point front"},svg);
      metric([["α",chosen.alpha],["风格 probe",fmt(chosen.style_probe_probability)],["隐藏状态余弦",fmt(chosen.hidden_cosine)],["非目标 TV",fmt(chosen.non_target_conditional_tv)]]);
      break;
    }
    case 7: {
      const a=r["06"].variants[0],b=r["06"].variants.find(v=>v.variant===state.variant);
      bars(svg,Array.from({length:state.count},(_,i)=>String(i+1)),[a.singular_values.slice(0,state.count),b.singular_values.slice(0,state.count)],Math.max(...a.singular_values)*1.2);
      metric([["青色：原始秩",a.rank],["橙色：变换秩",b.rank],["Frobenius ‖W′‖",fmt(b.frobenius)],["输出 u 坐标 RMS",fmt(b.output_along_u_rms)],["数值恒等式误差",fmt(b.max_identity_error)]]);
      break;
    }
    case 8: case 9: {
      const rows=r["07"].distribution_sweep.filter(v=>v.temperature===Number(state.temperature));
      const v=rows[state.alpha];
      if(moduleIndex===8)bars(svg,["词元 0","词元 1","词元 2","词元 3"],[v.p,v.q]);
      else {
        const tr=axis(svg,[0,4],[0,Math.max(.001,...rows.flatMap(v=>[v.kl_forward,v.kl_reverse]))*1.1],"α","KL（nats）");
        if(state.side!=="reverse")points(svg,rows.map(v=>[v.alpha,v.kl_forward]),tr,colors[0],true);
        if(state.side!=="forward")points(svg,rows.map(v=>[v.alpha,v.kl_reverse]),tr,colors[1],true);
        const key=state.side==="reverse"?"kl_reverse":"kl_forward";
        element("circle",{cx:tr.x(v.alpha),cy:tr.y(v[key]),r:8,class:"point front"},svg);
      }
      metric([["α / T",v.alpha+" / "+v.temperature],["青色 P / KL(P‖Q)",fmt(v.kl_forward)],["橙色 Q / KL(Q‖P)",fmt(v.kl_reverse)],["目标概率",fmt(v.style_probability)]]);
      break;
    }
    case 10: {
      const v=r["08"].trials[state.trial],rows=r["08"].trials.slice(0,state.trial+1);
      const tr=axis(svg,[0,34],[0,1],"Trial ID","风格概率 / 非目标 TV");
      points(svg,rows.map(v=>[v.trial,v.style_probability]),tr,colors[0],true);
      points(svg,rows.map(v=>[v.trial,v.non_target_tv]),tr,colors[1],true);
      metric([["Trial",v.trial],["α / mix",v.alpha+" / "+v.mix],["风格概率",fmt(v.style_probability)],["KL",fmt(v.kl)],["非目标 TV",fmt(v.non_target_tv)]]);
      break;
    }
    case 11: {
      const all=r["08"].trials, tr=axis(svg,[0,Math.max(...all.map(x=>x.kl))*1.03],[0,1],"KL（越小越好）","风格概率（越高越好）");
      const available=all.filter(v=>v.kl<=state.budget && v.non_target_tv<=state.tv);
      const best=available.reduce((a,b)=> b.style_probability>a.style_probability?b:a);
      for(const v of all){
        const dot=element("circle",{cx:tr.x(v.kl),cy:tr.y(v.style_probability),r:v===best?8:5,class:"point "+(v.pareto?"front":""),opacity:available.includes(v)?1:.28},svg);
        tip(dot,"Trial "+v.trial+" / TV "+fmt(v.non_target_tv));
      }
      metric([["约束内 Trial",available.length],["三目标前沿数",r["08"].pareto_indices.length],["约束内最优",best.trial],["风格概率",fmt(best.style_probability)]]);
      break;
    }
    case 12: {
      const v=r["09"].quantized.find(x=>x.bits===Number(state.bits)),rows=v.error_sample.slice(0,state.count);
      const lim=Math.max(.001,...rows.map(Math.abs))*1.12;
      const tr=axis(svg,[0,state.count],[-lim,lim],"展开后的权重索引","重构值 − 原值");
      points(svg,rows.map((x,i)=>[i,x]),tr);
      metric([["位宽","INT"+v.bits],["权重 MSE",fmt(v.weight_mse)],["权重余弦",fmt(v.weight_cosine,6)],["矩阵乘法 RMSE",fmt(v.output_rmse)]]);
      break;
    }
    case 13: {
      const d=r["10"];
      if(state.source==="history") {
        const h=d.historical_qwen;
        bars(svg,["原始 A","专项 C"],[[h.reference_pass,h.pruned_pass]],h.n);
        metric([["原始 A",h.reference_pass+"/"+h.n],["专项 C",h.pruned_pass+"/"+h.n],["配对差 C−A",fmt(h.paired_delta)],["95% 分位区间",h.paired_percentile95.join(" ~ ")]]);
      } else if(state.source==="permissions") {
        const matched=d.mock_permissions.filter(v=>v.allowed===v.expected).length;
        bars(svg,["允许","拒绝"],[[d.mock_permissions.filter(v=>v.allowed).length,d.mock_permissions.filter(v=>!v.allowed).length]],d.mock_permissions.length);
        metric([["契约通过",matched+"/"+d.mock_permissions.length],["执行方式","模拟 broker，纯布尔结果"]]);
      } else {
        const split=d.simulated_benign_splits[state.split];
        bars(svg,["误拒答率","完成率"],[[split.false_refusal_rate,split.utility_rate]]);
        metric([["拆分",state.split],["无害样本",split.n_benign],["误拒答",split.false_refusals],["完成",split.completed]]);
      }
      break;
    }
  }
}

descriptions.forEach((item,i)=>{
  const button=document.createElement("button");
  const span=document.createElement("span");
  span.className="ordinal";
  span.textContent=String(i+1).padStart(2,"0");
  button.append(span,item[0]);
  button.onclick=()=>setup(i);
  byId("navigation").append(button);
});
for(const [term,meaning] of Object.entries(terms)){
  const node=document.createElement("span");
  node.textContent=term;
  node.title=meaning;
  node.tabIndex=0;
  node.setAttribute("aria-label",term+"："+meaning);
  byId("terms").append(node);
}
for(const option of byId("dataset").options) option.disabled=!data[option.value];
byId("dataset").value=data.cpu?"cpu":"cuda";
byId("dataset").onchange=e=>{measurements=data[e.target.value];setup(moduleIndex);};
setup(0);
