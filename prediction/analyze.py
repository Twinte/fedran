"""Audit data, fit grouped development predictors or score a frozen evaluation."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from .audit import audit
from .io import lock, save_json, csv_write, checked_complete, mark_complete, sha
from .regression import (nested_predictions, select_penalty, fit, predict,
                         balanced_weights, precision_plan)


def metrics(predictions):
    buckets=defaultdict(list)
    for row in predictions:
        if row["alpha"]==0: continue
        base=(row["seed"],row["model"],row["horizon"],row["target"])
        if row["family"]!="control": buckets[base+("shifted",)].append(row)
        buckets[base+(row["family"],)].append(row)
    out=[]
    for (seed,model,horizon,target,scope),rows in buckets.items():
        w=balanced_weights(rows)
        errors=np.asarray([r["predicted"]-r["observed"] for r in rows])
        actual=np.asarray([r["observed"] for r in rows])
        forecast=np.asarray([r["predicted"] for r in rows])
        band=lambda a:np.where(a>1,1,np.where(a < -1,-1,0))
        out.append({"seed":seed,"model":model,"horizon":horizon,"target":target,"scope":scope,
                    "mae":float(w@np.abs(errors)),"rmse":float(np.sqrt(w@errors**2)),
                    "band_accuracy":float(w@(band(actual)==band(forecast)))})
    return out


def confusion(predictions):
    counts=defaultdict(int)
    for r in predictions:
        if r["alpha"]==0 or r["family"]=="control" or r["target"]!="C": continue
        band=lambda v:"harm" if v>1 else "benefit" if v < -1 else "near_zero"
        counts[r["model"],r["horizon"],band(r["observed"]),band(r["predicted"])]+=1
    return [{"model":m,"horizon":h,"observed_band":o,"predicted_band":p,"count":n}
            for (m,h,o,p),n in counts.items()]


def paired_differences(scores,horizon):
    index={(r["seed"],r["model"]):r["mae"] for r in scores
           if r["horizon"]==horizon and r["target"]=="C" and r["scope"]=="shifted"}
    seeds=sorted({s for s,m in index})
    return [{"seed":s,"difference":index[s,"P1"]-index[s,"P2"]} for s in seeds]


def summary_report(out,manifest,scores,plan=None,inference=None):
    c=manifest["config"];stage=manifest["stage"]
    lines=["# Prediction study — "+stage,"",
        "**SMOKE ONLY: execution check; no scientific interpretation.**" if c.get("smoke") else
        ("Nested development predictions; not final held-out evidence." if stage=="development" else
         "Frozen predictors evaluated on new seed blocks and intermediate severities."),
        "", "The main endpoint is C at round "+str(max(c["horizons"]))+
        ". Positive paired MAE difference favors P2 over P1.",
        "", "| Horizon | Target | Model | Seed-mean MAE (pp) | Seed-mean RMSE (pp) |",
        "|---:|---|---|---:|---:|"]
    for h in c["horizons"]:
        for target in ("C","G"):
            for name in c["models"]:
                group=[r for r in scores if r["horizon"]==h and r["target"]==target and r["model"]==name and r["scope"]=="shifted"]
                lines.append(f"| {h} | {target} | {name} | {np.mean([r['mae'] for r in group]):.3f} | {np.mean([r['rmse'] for r in group]):.3f} |")
    if plan:
        lines += ["","## Evaluation planning","",
                  f"Selected evaluation seed count: {plan['selected_n']}. Within precision cap: {plan['within_cap']}.",
                  "This is development-only planning; no evaluation is launched automatically.",
                  "Inspect the development diagnostics and freeze explicitly with python -m prediction.freeze followed by this artifact path."]
    if inference:
        lines += ["","## Primary held-out comparison","",
                  f"Mean MAE(P1) − MAE(P2): {inference['mean_difference_pp']:.3f} pp.",
                  f"95% paired seed-level t interval: {inference['ci95']}.",
                  f"Lower bound exceeds the declared 0.5 pp margin: {inference['exceeds_margin']}.",
                  "Intervals are conditional on this benchmark and fixed image set; secondary metrics do not replace the primary result."]
    lines += ["","## Files and interpretation","",
              "- predictions.csv: out-of-fold development or frozen evaluation forecasts.",
              "- seed_metrics.csv: balanced errors per seed, family, horizon and outcome.",
              "- sign_confusion.csv: secondary +/-1 pp observed/predicted cost bands; counts are correlated rows.",
              "- rows.json and outcomes.csv: paired outcomes and arrival feature records.",
              "- audit.json: provenance, endpoint and stream checks.",
              "- models.json: final development models (evaluation uses the frozen copy).",
              "- SPOT is a documented bounded-memory, arrival-time adaptation, not an end-to-end reproduction.",
              "- A successful fixed-stream prediction does not establish reciprocal-federation or driving-data validity."]
    (out/"report.md").write_text("\n".join(lines)+"\n")


def analyze(root):
    root=Path(root).resolve()
    with lock(root):
        out=root/"analysis"
        if checked_complete(out):
            print("SKIP verified analysis",out,flush=True)
            return out
        manifest,rows,checks=audit(root)
        c=manifest["config"]
        out.mkdir(exist_ok=True)
        save_json(out/"rows.json",rows)
        csv_write(out/"outcomes.csv",rows)
        save_json(out/"audit.json",{"passed":len(checks),"failed":0,"checks":checks})
        predictions,fold_audit,models=[],[],{}
        for h in c["horizons"]:
            subset=[r for r in rows if r["horizon"]==h]
            for target in ("C","G"):
                for name in c["models"]:
                    key=f"{h}/{target}/{name}"
                    if manifest["stage"]=="development":
                        pred,folds=nested_predictions(subset,name,target,c["ridge_penalties"])
                        predictions.extend(pred)
                        fold_audit.append({"horizon":h,"target":target,"model":name,"folds":folds})
                        penalty,selection=select_penalty(subset,name,target,c["ridge_penalties"])
                        models[key]={"fit":fit(subset,name,target,penalty),"selection":selection}
                    else:
                        frozen=manifest["frozen_evaluation"]
                        dev=Path(frozen["development_artifact"])
                        from .freeze import verify_frozen
                        if verify_frozen(dev)!=frozen: raise RuntimeError("Frozen evaluation plan changed")
                        saved=json.loads((dev/"frozen"/"models.json").read_text())[key]["fit"]
                        for r,value in zip(subset,predict(saved,subset)):
                            predictions.append({**{k:r[k] for k in ("seed","condition","family","alpha","horizon")},
                                "model":name,"target":target,"observed":r[target],"predicted":float(value)})
            print("ANALYZED horizon",h,flush=True)
        csv_write(out/"predictions.csv",predictions)
        scores=metrics(predictions)
        csv_write(out/"seed_metrics.csv",scores)
        csv_write(out/"sign_confusion.csv",confusion(predictions))
        differences=paired_differences(scores,max(c["horizons"]))
        csv_write(out/"primary_paired_errors.csv",differences)
        extra=[]
        if manifest["stage"]=="development":
            save_json(out/"models.json",models)
            save_json(out/"folds.json",fold_audit)
            plan=precision_plan([r["difference"] for r in differences],c["precision"])
            if c.get("smoke"):
                plan={**plan,"smoke":True,"selected_n":2,"within_cap":True,"precision_claim":False}
            save_json(out/"precision_plan.json",plan)
            summary_report(out,manifest,scores,plan=plan)
            extra=["models.json","folds.json","precision_plan.json"]
        else:
            d=np.asarray([r["difference"] for r in differences])
            half=float(t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
            mean=float(d.mean())
            inference={"n_seeds":len(d),"mean_difference_pp":mean,"ci95":[mean-half,mean+half],
                       "margin_pp":c["precision"]["meaningful_gain_pp"],
                       "exceeds_margin":bool(mean-half>c["precision"]["meaningful_gain_pp"]) if not c.get("smoke") else None,
                       "smoke":bool(c.get("smoke"))}
            save_json(out/"inference.json",inference)
            summary_report(out,manifest,scores,inference=inference)
            extra=["inference.json"]
        mark_complete(out,["rows.json","outcomes.csv","audit.json","predictions.csv","seed_metrics.csv",
            "sign_confusion.csv","primary_paired_errors.csv","report.md"]+extra,
            run_manifest_sha256=sha(root/"manifest.json"),stage=manifest["stage"])
        print(f"REPORT {out/'report.md'}\nAUDIT {len(checks)} checks passed",flush=True)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact",type=Path)
    analyze(parser.parse_args().artifact)


if __name__=="__main__":
    main()
