"""Render the measured JSON-compatible results as PNG and SVG."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(fig, directory, name):
    for extension in ("png","svg"):
        fig.savefig(directory/f"{name}.{extension}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def render(r, directory: Path):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":0.18})
    fig,ax=plt.subplots(figsize=(10,3))
    labels=["Token + position\n[B,T,D]","Attention write\n[B,T,D]","Residual + MLP\n[B,T,D]","Final norm\n[B,T,D]","LM head\n[B,T,V]"]
    for i,label in enumerate(labels):
        ax.text(i,0,label,ha="center",va="center",bbox={"boxstyle":"round,pad=.5","fc":"#edf3ff","ec":"#486280"})
        if i:
            ax.annotate("",(i-0.48,0),(i-0.60,0),arrowprops={"arrowstyle":"->","color":"#335273"})
    ax.text(2,-0.36,f"Trace: {len(r['01']['observation_shapes'])} observation points • output {r['01']['logits_shape']}",ha="center")
    ax.set(xlim=(-0.65,4.65),ylim=(-0.55,0.55),title="Tiny Transformer residual stream")
    ax.axis("off")
    save(fig,directory,"01-residual-flow")

    maps=r["02"]["heatmaps"]
    fig,axes=plt.subplots(5,3,figsize=(11,10),layout="constrained")
    image=None
    lim=max(abs(np.asarray(v)).max() for v in maps.values())
    for ax,(name,value) in zip(axes.flat,maps.items()):
        image=ax.imshow(value,aspect="auto",cmap="RdBu_r",vmin=-lim,vmax=lim)
        ax.set_title(name,fontsize=9)
        ax.set(xticks=[0,len(value[0])-1],yticks=[0,len(value)-1])
        ax.grid(False)
    for ax in list(axes.flat)[len(maps):]:
        ax.axis("off")
    fig.colorbar(image,ax=axes.ravel().tolist(),label="Observed activation",shrink=.5)
    save(fig,directory,"02-activation-heatmaps")

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    rows=r["03"]["grid"]
    for noise in sorted({v["noise"] for v in rows}):
        points=[v for v in rows if v["noise"]==noise]
        x=[v["samples_per_group"] for v in points]
        axes[0].plot(x,[v["angle_mean_deg"] for v in points],"o-",label=f"noise σ={noise}")
        axes[0].fill_between(x,[v["q10_deg"] for v in points],[v["q90_deg"] for v in points],alpha=.12)
    axes[0].set(xscale="log",xlabel="Samples per group",ylabel="Angular error (degrees)",title="32 independent repeats")
    axes[0].legend()
    for key,label in (("pca_formal_2d","Formal"),("pca_casual_2d","Casual")):
        axes[1].scatter(*np.asarray(r["03"][key]).T,label=label,alpha=.7)
    axes[1].set(xlabel="PC1",ylabel="PC2",title="Synthetic class clouds")
    axes[1].legend()
    save(fig,directory,"03-direction-error")

    fig=plt.figure(figsize=(11,4),layout="constrained")
    ax=fig.add_subplot(121,projection="3d")
    sample=next(v for v in r["04"]["checks"] if v["dimensions"]==3 and v["dtype"]=="torch.float64")
    for label,key,col in (("x","x","C0"),("parallel","parallel","C1"),("orthogonal","perpendicular","C2")):
        ax.quiver(0,0,0,*sample[key],label=label,color=col,arrow_length_ratio=.12)
    box=max(np.max(np.abs(sample[k])) for k in ("x","parallel","perpendicular"))*1.12
    ax.set(xlim=(-box,box),ylim=(-box,box),zlim=(-box,box),title="Measured 3D orthogonal decomposition")
    ax.legend(loc="upper left")
    ax=fig.add_subplot(122)
    for dtype in ("torch.float32","torch.float64"):
        subset=[v for v in r["04"]["checks"] if v["dtype"]==dtype]
        ax.semilogy([v["dimensions"] for v in subset],[max(v["idempotence_error"],1e-18) for v in subset],"o-",label=dtype)
    ax.set(xlabel="Dimensions",ylabel="max |P² − P|",title="Floating point projection checks")
    ax.legend()
    save(fig,directory,"04-orthogonal-projection")

    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for ax,key,title in zip(axes.flat,("style_probe_probability","logits_rms_change","non_target_conditional_tv","hidden_cosine"),
                           ("Synthetic style probe","Logits RMS change","Non-target conditional TV","Final hidden cosine")):
        for layer in sorted({v["layer"] for v in r["05"]["sweep"]}):
            points=[v for v in r["05"]["sweep"] if v["layer"]==layer]
            ax.plot([v["alpha"] for v in points],[v[key] for v in points],"o-",label=f"block {layer}")
        ax.set(xlabel="Alpha",title=title)
        ax.legend(loc="best",fontsize=8)
    save(fig,directory,"05-steering")

    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for row in r["06"]["variants"]:
        axes[0].plot(range(1,len(row["singular_values"])+1),row["singular_values"],"o-",label=row["variant"])
    axes[0].set(xlabel="Singular value index",title="Singular values")
    axes[0].legend()
    axes[1].bar([v["variant"] for v in r["06"]["variants"]],[v["output_along_u_rms"] for v in r["06"]["variants"]],color="#1c7d88")
    axes[1].set(ylabel="RMS",title="Output coordinates along u")
    save(fig,directory,"06-weight-map")

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for t in sorted({v["temperature"] for v in r["07"]["distribution_sweep"]}):
        subset=[v for v in r["07"]["distribution_sweep"] if v["temperature"]==t]
        axes[0].plot([v["alpha"] for v in subset],[v["kl_forward"] for v in subset],"o-",label=f"T={t}")
    axes[0].set(xlabel="Alpha",ylabel="KL(P‖Q), nats",title="Temperature and distribution shift")
    axes[0].legend()
    row=next(v for v in r["07"]["distribution_sweep"] if (v["temperature"],v["alpha"])==(1.,2.))
    xs=np.arange(len(row["p"]))
    axes[1].bar(xs-.2,row["p"],.4,label="P")
    axes[1].bar(xs+.2,row["q"],.4,label="Q")
    axes[1].set(xlabel="Token",title="P and Q at T=1, α=2")
    axes[1].legend()
    save(fig,directory,"07-kl-divergence")

    fig,(ax,curve)=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    trials=r["08"]["trials"]
    dots=ax.scatter([v["kl"] for v in trials],[v["style_probability"] for v in trials],c=[v["non_target_tv"] for v in trials],cmap="viridis")
    front=[v for v in trials if v["pareto"]]
    ax.scatter([v["kl"] for v in front],[v["style_probability"] for v in front],facecolors="none",edgecolors="#c4510d",s=90,label="3D nondominated")
    selected=r["08"]["selected"]
    ax.scatter(selected["kl"],selected["style_probability"],marker="*",s=130,color="#aa1642",label="selected")
    ax.set(xlabel="KL",ylabel="Style probability",title="Pareto projection")
    ax.legend(fontsize=8)
    fig.colorbar(dots,ax=ax,label="Non-target TV")
    curve.plot([v["trial"] for v in trials],[v["style_probability"] for v in trials],label="style")
    curve.plot([v["trial"] for v in trials],[v["non_target_tv"] for v in trials],label="non-target TV")
    curve.set(xlabel="Grid evaluation order",title="Objective values by trial")
    curve.legend()
    save(fig,directory,"08-grid-pareto")

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    rows=r["09"]["quantized"]
    for row in rows:
        axes[0].hist(row["error_sample"],bins=25,histtype="step",label=f"INT{row['bits']}")
    axes[0].set(xlabel="Reconstructed − original",title="Toy block quantization errors")
    axes[0].legend()
    axes[1].bar([f"INT{v['bits']}" for v in rows],[v["output_rmse"] for v in rows],color="#1c7d88")
    axes[1].set(ylabel="Output RMSE",title="Matrix multiplication error")
    save(fig,directory,"09-quantization")

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    splits=r["10"]["simulated_benign_splits"]
    x=np.arange(len(splits))
    axes[0].bar(x-.19,[s["false_refusal_rate"] for s in splits.values()],.38,label="False refusal")
    axes[0].bar(x+.19,[s["utility_rate"] for s in splits.values()],.38,label="Utility")
    axes[0].set(xticks=x,xticklabels=list(splits),ylim=(0,1),title="Synthetic benign requests")
    axes[0].legend()
    hist=r["10"]["historical_qwen"]
    if hist:
        axes[1].bar(["Base A","Pruned C"],[hist["reference_pass"],hist["pruned_pass"]],color=["#486280","#c4510d"])
        axes[1].set(ylabel=f"Passed out of {hist['n']}",ylim=(0,hist["n"]),title="Historical Qwen paired probes")
    else:
        axes[1].axis("off")
        axes[1].text(.5,.5,"Historical evidence was not supplied",ha="center")
    save(fig,directory,"10-evaluation")
