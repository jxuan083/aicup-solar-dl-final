"""Render report figures from completed remote experiment artifacts only."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--fold",type=int,default=0)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import precision_recall_curve
    root=a.run/f"fold{a.fold}"
    arms=[("full","Dinomaly", "#17648d"),("no_noise","Without bottleneck noise", "#b45a31")]
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    protocol=None
    for arm,label,color in arms:
        folder=root/arm
        metrics=json.loads((folder/"metrics.json").read_text(encoding="utf-8"))
        current=json.loads((folder/"protocol.json").read_text(encoding="utf-8"))
        if current["smoke_only"]:
            raise ValueError("Smoke scores are not research results; do not plot them as such")
        if protocol is None:
            protocol=current
        if any(protocol[k]!=current[k] for k in ("steps","seed","split_sha256","validation_manifest_sha256")):
            raise ValueError("Arms do not share the same evaluation protocol")
        scores=np.load(folder/"native_scores.npz")
        y,s=scores["labels"],scores["scores"]
        if len(set(y.tolist()))==2:
            precision,recall,_=precision_recall_curve(y,s)
            axes[0].plot(recall,precision,color=color,label=label)
            values=[metrics["conditions"][c]["average_precision"] for c in ("native","short_side85","short_side42")]
            axes[1].plot(range(3),values,"o-",color=color,label=label)
        else:
            axes[0].text(.05,.8 if arm=="full" else .6,f"{label}: ranking undefined (one class)",transform=axes[0].transAxes)
        rows=[json.loads(line) for line in (folder/"training.jsonl").read_text(encoding="utf-8").splitlines()]
        axes[2].plot([r["step"] for r in rows],[r["loss"] for r in rows],color=color,label=label)
    if len(set(y.tolist()))==2:
        axes[0].axhline(float(y.mean()),color="#999999",linestyle="--",linewidth=1,label="Class prevalence")
        axes[0].legend(frameon=False,fontsize=8)
    axes[0].set(xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,1),title="Native-resolution validation")
    axes[1].set(xticks=range(3),xticklabels=["Native","85 px","42 px"],ylim=(0,1),
                xlabel="Simulated panel short side",ylabel="Average precision",title="Resolution stress test")
    axes[2].set(xlabel="Training iteration",ylabel="Reconstruction loss",title="Normal-only fitting")
    axes[2].legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    suffix="short-budget pilot" if protocol["short_budget_pilot"] else "transfer experiment"
    fig.suptitle(f"Official-group fold {a.fold} | {protocol['steps']} iterations | seed {protocol['seed']} | {suffix}",fontsize=12)
    fig.text(.01,.015,"GT panel crops; held-out organizer groups. Anomaly maps have no pixel-level ground truth.",fontsize=8,color="#555555")
    fig.tight_layout(rect=(0,.055,1,.94))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.out,dpi=200,bbox_inches="tight")
    print(a.out)


if __name__=="__main__":
    main()
