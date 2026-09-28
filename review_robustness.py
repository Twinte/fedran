"""Additional artifact-only provenance audit and paired factorial contrasts.

Run after `python -m robustness.analyze <directory>`. These contrasts are
descriptive diagnostics, not additional predeclared significance tests.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def review(root):
    root=Path(root)
    manifest=json.loads((root/"manifest.json").read_text()); c=manifest["config"]
    checks=[]; summaries=[]
    splits={int(p.stem.split("_")[1]):np.load(p) for p in (root/"splits").glob("*.npz")}
    for p in root.glob("runs/*/complete.json"):
        directory=p.parent; s=json.loads((directory/"summary.json").read_text()); summaries.append(s)
        archives=json.loads((directory/"replay_archives.json").read_text())
        split=splits[s["seed"]]
        allowed=[set(split["region_A"]),set(split["region_A"] if s["layout"]=="shared" else split["region_B_disjoint"])]
        valid=True
        for phase,vehicles in archives.items():
            for vehicle,items in vehicles.items():
                valid &= len(items)<=c["memory_capacity"]
                valid &= all(index in allowed[region] for index,region in items)
                if phase=="destination":
                    origin=0 if int(vehicle)==0 else 1
                    valid &= all(region==origin for _,region in items)
        checks.append(dict(check="replay_provenance:"+directory.name,passed=bool(valid)))
        with (directory/"budget.csv").open() as f:budget=list(csv.DictReader(f))
        expected_clients=2 if s["mode"]=="local" else 2*c["clients_per_region"]
        valid=all(int(r["client_count"])==expected_clients for r in budget)
        valid &= all(int(r["replay_examples"])==2*int(r["focal_replay_examples"]) for r in budget)
        for r in budget:
            if s["mode"]=="local":alpha=0
            elif s["mode"]=="regional":alpha=1
            elif s["mode"].startswith("adaptive"):
                dwell=int(r["round"])+(c["warmup_rounds"] if s["condition"]=="stay" else 0)
                alpha=min(c["mixing_cap"],dwell/c["mixing_horizon"])
            else:alpha=c["mixing_cap"]
            valid &= abs(float(r["focal_alpha"])-alpha)<1e-12
        checks.append(dict(check="method_budget:"+directory.name,passed=bool(valid)))
    selection=json.loads((root/"selection.json").read_text())
    scores={rate:np.mean([r["selection_loss"] for r in summaries if r["stage"]=="calibration"
           and r["split"]=="validation" and r["condition"]=="stay" and r["learning_rate"]==rate])
           for rate in c["learning_rates"]}
    checks.append(dict(check="independent_rate_selection",passed=min(scores,key=lambda r:(scores[r],r))==selection["selected_learning_rate"]))
    for name,digest in manifest["source"].items():
        checks.append(dict(check="unchanged_source:"+name,passed=hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest))
    contrasts=[]
    by_key={(r["seed"],r["condition"],r["mode"]):r for r in summaries if r["stage"]=="mechanism"}
    for condition in sorted({r["condition"] for r in summaries if r["stage"]=="mechanism"}):
        for seed in c["evaluation_seeds"]:
            for name,a,b in [("replay_at_fixed_mixing","fixed_replay","fixed"),
                             ("replay_at_adaptive_mixing","adaptive_replay","adaptive"),
                             ("adaptive_without_replay","adaptive","fixed"),
                             ("adaptive_with_replay","adaptive_replay","fixed_replay")]:
                lhs,rhs=by_key[seed,condition,a],by_key[seed,condition,b]
                contrasts.append(dict(seed=seed,condition=condition,contrast=name,
                    retention_loss_difference_pp=lhs["retention_loss_pp"]-rhs["retention_loss_pp"],
                    destination_accuracy_difference_pp=lhs["destination_end_accuracy_pct"]-rhs["destination_end_accuracy_pct"]))
    output=root/"analysis"
    with (output/"paired_mechanism_contrasts.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(contrasts[0]));writer.writeheader();writer.writerows(contrasts)
    (output/"additional_audit.json").write_text(json.dumps(checks,indent=2)+"\n")
    (output/"review_robustness.py").write_bytes(Path(__file__).read_bytes())
    print("ADDITIONAL AUDIT",sum(r["passed"] for r in checks),"/",len(checks))
    for condition in sorted({r["condition"] for r in contrasts}):
        for name in ["replay_at_fixed_mixing","replay_at_adaptive_mixing","adaptive_without_replay","adaptive_with_replay"]:
            rows=[r for r in contrasts if r["condition"]==condition and r["contrast"]==name]
            print(condition,name,"retention delta",round(np.mean([r["retention_loss_difference_pp"] for r in rows]),3),
                  "destination delta",round(np.mean([r["destination_accuracy_difference_pp"] for r in rows]),3))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("directory")
    review(parser.parse_args().directory)
