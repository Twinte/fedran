"""Artifact-only analysis for the robustness campaign."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path,rows):
    if not rows:return
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def analyze(root):
    root=Path(root)
    c=json.loads((root/"manifest.json").read_text())["config"]
    selected=json.loads((root/"selection.json").read_text())
    plan=json.loads((root/"resolved_plan.json").read_text())
    summaries=[]; checks=[]; directories={}
    for complete in sorted(root.glob("runs/*/complete.json")):
        directory=complete.parent
        s=json.loads((directory/"summary.json").read_text())
        summaries.append(s)
        key=tuple(s[k] for k in ["stage","seed","layout","condition","mode","learning_rate"])
        directories[key]=directory
        metrics=load_csv(directory/"metrics.csv"); budget=load_csv(directory/"budget.csv")
        phases=1 if s["stage"]=="calibration" else 2
        expected=2*(1+3*c["destination_rounds"])
        if phases==2:expected+=2*(1+3*c["return_rounds"])
        checks.append(dict(check="records:"+directory.name,passed=len(metrics)==expected and all(
            np.isfinite(float(r[k])) for r in metrics for k in ["accuracy","macro_accuracy","loss"])))
        checks.append(dict(check="budget:"+directory.name,passed=all(int(r["samples_per_client"])==c["samples_per_client_round"]
             and int(r["max_active_archive"])<=c["memory_capacity"] for r in budget)))
        if s["mode"].endswith("_replay"):
            required=0 if s["condition"]=="stay" else round(c["replay_fraction"]*c["samples_per_client_round"])
            checks.append(dict(check="replay:"+directory.name,passed=all(int(r["focal_replay_examples"])==required for r in budget)))
    checks.append(dict(check="planned_branch_count",passed=len(summaries)==len(plan),detail=f"{len(summaries)}/{len(plan)}"))
    planned={tuple(j[k] for k in ["stage","seed","layout","condition","mode","learning_rate"]) for j in plan}
    checks.append(dict(check="exact_planned_conditions",passed=set(directories)==planned))
    for split in root.glob("splits/*.npz"):
        d=np.load(split)
        checks.append(dict(check="split:"+split.name,passed=len(d["region_A"])==len(d["region_B_disjoint"])
            and not set(d["region_A"])&set(d["region_B_disjoint"])
            and not set(d["train"])&set(d["validation"])))
    for seed in c["evaluation_seeds"]:
        for mode in ["local","regional"]:
            keys=[("construction",seed,"shared",cond,mode,selected["selected_learning_rate"])
                  for cond in ["stay","move_unchanged"]]
            if all(k in directories for k in keys):
                a,b=[load_csv(directories[k]/"metrics.csv") for k in keys]
                delta=max(abs(float(x[field])-float(y[field])) for x,y in zip(a,b) for field in ["accuracy","loss"])
                checks.append(dict(check=f"shared_unchanged_control:{seed}:{mode}",passed=delta==0,detail=delta))
    for seed in c["calibration_seeds"]+c["evaluation_seeds"]:
        source=[r["source_pre_accuracy_pct"] for r in summaries if r["seed"]==seed]
        checks.append(dict(check=f"matched_source:{seed}",passed=max(source)-min(source)<1e-5))
    manifest=json.loads((root/"manifest.json").read_text())
    for name,digest in manifest["source"].items():
        checks.append(dict(check="source_snapshot:"+name,passed=hashlib.sha256((root/"source"/name).read_bytes()).hexdigest()==digest))
    # Exact paired stationary controls for every mode, pool layout, and seed.
    lookup={(r["stage"],r["seed"],r["layout"],r["mode"],r["learning_rate"]):r for r in summaries if r["condition"]=="stay"}
    for r in summaries:
        control=lookup[r["stage"],r["seed"],r["layout"],r["mode"],r["learning_rate"]]
        r["excess_retention_loss_pp"]=r["retention_loss_pp"]-control["retention_loss_pp"]
    fields=["source_pre_accuracy_pct","first_local_loss_pp","first_mixing_loss_pp","retention_loss_pp",
            "excess_retention_loss_pp","arrival_accuracy_pct","destination_end_accuracy_pct","selection_loss"]
    group_fields=["stage","layout","condition","mode","learning_rate"]
    aggregate=[]
    for key in sorted({tuple(r[k] for k in group_fields) for r in summaries}):
        group=[r for r in summaries if tuple(r[k] for k in group_fields)==key]
        item={**dict(zip(group_fields,key)),"n":len(group)}
        for field in fields:
            values=np.array([r[field] for r in group]); item[field+"_mean"]=float(values.mean())
            item[field+"_sd"]=float(values.std(ddof=1)) if len(values)>1 else 0.
        aggregate.append(item)
    out=root/"analysis";out.mkdir(exist_ok=True)
    allkeys=list(dict.fromkeys(k for r in summaries for k in r))
    write_csv(out/"per_run.csv",[{k:r.get(k,"") for k in allkeys} for r in summaries])
    write_csv(out/"aggregate.csv",aggregate)
    (out/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")
    fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
    for ax,condition in zip(axes,["noise_high","label_high","blur_high"]):
        groups=[r for r in aggregate if r["stage"]!="calibration" and r["condition"]==condition and r["layout"]=="disjoint"]
        labels=[r["mode"] for r in groups]
        values=[r["excess_retention_loss_pp_mean"] for r in groups]
        errors=[r["excess_retention_loss_pp_sd"] for r in groups]
        ax.bar(range(len(groups)),values,yerr=errors,capsize=3)
        ax.set_xticks(range(len(groups)),labels,rotation=45,ha="right")
        ax.axhline(0,color="gray",linewidth=.8)
        ax.set(title=condition,ylabel="Excess retention loss vs stationary (pp)")
    fig.suptitle("Disjoint pools; mean ± sample SD across new seeds")
    fig.savefig(out/"robustness.png",dpi=180);fig.savefig(out/"robustness.pdf");plt.close(fig)
    lines=["# Robustness results","",f"Completed {len(summaries)}/{len(plan)} branches.",
           f"Selected adaptation learning rate: **{selected['selected_learning_rate']}** using stationary validation loss only.",
           f"Integrity checks: {sum(x['passed'] for x in checks)}/{len(checks)} passed.","",
           "Values are mean ± sample SD across seeds, not confidence intervals. Excess retention loss is paired against each method's stationary control.","",
           "## Stationary validation sensitivity","",
           "| Learning rate | Mode | First local loss (pp) | Final retention loss (pp) | Selection loss |",
           "|---:|---|---:|---:|---:|"]
    def fmt(r,k):return f"{r[k+'_mean']:.2f} ± {r[k+'_sd']:.2f}"
    for r in aggregate:
        if r["stage"]=="calibration" and r["condition"]=="stay":
            lines.append(f"| {r['learning_rate']} | {r['mode']} | {fmt(r,'first_local_loss_pp')} | {fmt(r,'retention_loss_pp')} | {r['selection_loss_mean']:.4f} |")
    lines += ["","## Evaluation on new seeds and new test images","",
              "| Pool layout | Condition | Method | Raw retention loss (pp) | Excess loss (pp) | Destination accuracy (%) |",
              "|---|---|---|---:|---:|---:|"]
    for r in aggregate:
        if r["stage"]!="calibration":
            lines.append(f"| {r['layout']} | {r['condition']} | {r['mode']} | {fmt(r,'retention_loss_pp')} | {fmt(r,'excess_retention_loss_pp')} | {fmt(r,'destination_end_accuracy_pct')} |")
    lines += ["","## Limits","",
              "- Controlled CIFAR-10 study; three seeds per stage, one model, fixed training budget and full connectivity.",
              "- Both pool layouts have equal per-region data counts; the initial pilot used larger regional pools and a different test subset.",
              "- Rates were selected on stationary validation loss; this does not optimize a retention/adaptation trade-off or prove the selected rate is universally best.",
              "- Fixed/adaptive mixing cross replay in an idealized regional learner. Full regional averaging is a separate alpha=1 reference.",
              "- The active replay archive is capped at 200 observations. A separate current-visit reservoir stores at most 200 observations for the next crossing.",
              "- Gaussian blur and noise levels are not matched in task difficulty or distributional distance.",
              "- Replay is a fixed-memory adaptation of the C²FL idea; decentralized networking and unlimited replay are not reproduced."]
    (out/"report.md").write_text("\n".join(lines)+"\n")
    print("REPORT",out/"report.md")
    print("CHECKS",sum(x["passed"] for x in checks),"/",len(checks))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("directory")
    analyze(parser.parse_args().directory)
