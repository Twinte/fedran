"""Post-run descriptive review; does not train models or fit predictors."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def describe(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a)>1 else None,
            "per_seed": a.tolist()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    args=parser.parse_args()
    root=args.artifact.resolve()
    manifest=json.loads((root/"manifest.json").read_text())
    c=manifest["config"]
    if c.get("smoke"):
        raise ValueError("This assessment requires the full diagnostic, not smoke output")
    pairs=read_csv(root/"analysis/paired_results.csv")
    lookup={(int(r["seed"]),r["condition"],float(r["alpha"]),int(r["horizon"])):r for r in pairs}
    seeds=c["seeds"]
    final={}
    for condition in c["conditions"]:
        final[condition]={}
        for alpha in c["alphas"]:
            final[condition][str(alpha)]={key:describe([float(lookup[seed,condition,alpha,c["rounds"]][key]) for seed in seeds])
                for key in ("additional_retention_cost_pp","destination_benefit_pp",
                            "stationary_adjusted_cost_pp","source_end_accuracy_pct",
                            "destination_end_accuracy_pct","retention_loss_pp")}
    curves=[]
    recomputed=0
    for seed in seeds:
        for condition in c["conditions"]:
            group=root/"groups"/f"seed_{seed}_{condition}"
            complete=json.loads((group/"complete.json").read_text())
            for name, expected in complete["files"].items():
                if hashlib.sha256((group/name).read_bytes()).hexdigest()!=expected:
                    raise RuntimeError(f"Changed input: {group/name}")
            rows=read_csv(group/"metrics.csv")
            index={(float(r["alpha"]),int(r["round"]),r["stage"],int(r["test_region"])):r for r in rows}
            for alpha in c["alphas"]:
                for h in range(1,c["rounds"]+1):
                    # Departure is common, so a source-accuracy difference is
                    # an independent equivalent calculation of retention cost.
                    cost=100*(float(index[0,h,"post",0]["accuracy"])-float(index[alpha,h,"post",0]["accuracy"]))
                    gain=100*(float(index[alpha,h,"post",1]["accuracy"])-float(index[0,h,"post",1]["accuracy"]))
                    curves.append(dict(seed=seed,condition=condition,alpha=alpha,round=h,
                                       additional_retention_cost_pp=cost,destination_benefit_pp=gain))
                    key=seed,condition,alpha,h
                    if key in lookup:
                        if not np.isclose(cost,float(lookup[key]["additional_retention_cost_pp"]),rtol=0,atol=1e-10):
                            raise RuntimeError("Reported cost does not match raw source accuracies")
                        if not np.isclose(gain,float(lookup[key]["destination_benefit_pp"]),rtol=0,atol=1e-10):
                            raise RuntimeError("Reported benefit does not match raw destination accuracies")
                        recomputed+=1
    out=root/"analysis"
    with (out/"review_curves.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(curves[0]))
        writer.writeheader(); writer.writerows(curves)
    temporal={}
    for condition in ("noise_high","label_high","blur_high"):
        temporal[condition]={str(h):{key:describe([float(lookup[seed,condition,1,h][key]) for seed in seeds])
            for key in ("additional_retention_cost_pp","destination_benefit_pp",
                        "source_end_accuracy_pct","retention_loss_pp")}
            for h in (1,10,30)}
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    project=Path(__file__).resolve().parent
    source_match=all(digest(project/k)==v for k,v in manifest["source"].items())
    upstream_match=all(digest(Path(c["upstream_artifact"])/k)==v for k,v in manifest["upstream_files"].items())
    assessment={"artifact":root.name,"seeds":seeds,"source_hashes_match":source_match,
                "upstream_hashes_match":upstream_match,"recomputed_paired_rows":recomputed,
                "final":final,"full_incorporation_temporal":temporal}
    (out/"review_summary.json").write_text(json.dumps(assessment,indent=2,allow_nan=False)+"\n")
    conditions=["noise_high","label_high","blur_high"]
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True)
    colors={.1:"#d07a12",.3:"#31916f",1:"#3464aa"}
    for col,condition in enumerate(conditions):
        for row,metric in enumerate(("additional_retention_cost_pp","destination_benefit_pp")):
            ax=axes[row,col]
            for alpha,color in colors.items():
                values=np.asarray([[next(x[metric] for x in curves if x["seed"]==seed and
                    x["condition"]==condition and x["alpha"]==alpha and x["round"]==h)
                    for h in range(1,c["rounds"]+1)] for seed in seeds])
                mean,sd=values.mean(0),values.std(0,ddof=1)
                rounds=np.arange(1,c["rounds"]+1)
                ax.plot(rounds,mean,color=color,label=f"α = {alpha:g}")
                ax.fill_between(rounds,mean-sd,mean+sd,color=color,alpha=.12)
            ax.axhline(0,color="black",linewidth=.7,linestyle="--")
            ax.grid(alpha=.15)
            if row==0: ax.set_title(condition.replace("_"," "))
            else: ax.set_xlabel("Destination training round")
            if col==0:
                ax.set_ylabel("Additional source retention cost (pp)" if row==0 else "Destination benefit (pp)")
    axes[0,0].legend(frameon=False)
    fig.suptitle("Regional incorporation versus local adaptation\nMean ± sample SD across three seeds; shaded bands are not confidence intervals")
    fig.tight_layout()
    fig.savefig(out/"temporal_effects.png",dpi=180)
    plt.close(fig)
    print(f"Recomputed {recomputed} paired rows; source hashes match={source_match}; upstream hashes match={upstream_match}")
    print("Saved review_summary.json, review_curves.csv and temporal_effects.png in",out)


if __name__=="__main__":
    main()
