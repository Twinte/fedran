"""Artifact-only audit and outcome extraction."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from pilot.core import seed_for, split_train, class_pools, fixed_test_indices
from robustness.core import regional_indices
from robustness.run import new_test_indices
from diagnostic.core import state_digest
from .core import archive_from_encounters, evaluation_indices, schedule, prior
from .io import checked_complete, assert_sources


def read_csv(path):
    with Path(path).open(newline="") as f: return list(csv.DictReader(f))


def audit(root):
    root=Path(root)
    manifest=json.loads((root/"manifest.json").read_text())
    assert_sources(manifest)
    c=manifest["config"]
    checks=[]
    def check(name,ok):
        checks.append({"name":name,"passed":bool(ok)})
        if not ok: raise RuntimeError("Audit failed: "+name)
    check("root completion hashes",checked_complete(root))
    plan=json.loads((root/"plan.json").read_text())
    with np.load(root/"test_partition.npz") as z: partition={k:z[k] for k in z.files}
    labels=partition["training_labels"]; test_labels=partition["test_labels"]
    check("reserved evaluation construction",np.array_equal(partition["reserved_evaluation"],
          evaluation_indices(test_labels,100,c["evaluation_selection_seed"])))
    check("development test construction",np.array_equal(partition["development"],new_test_indices(test_labels,100)))
    check("test holdout isolation",not set(partition["reserved_evaluation"])&set(partition["development"]) and
          not set(partition["reserved_evaluation"])&set(fixed_test_indices(test_labels,100)))
    if c.get("smoke"):
        expected_test=np.concatenate([partition["development"][test_labels[partition["development"]]==k][:c["evaluation_per_class"]] for k in range(10)])
    else: expected_test=partition["development"] if manifest["stage"]=="development" else partition["reserved_evaluation"]
    check("active test partition",np.array_equal(partition["active"],expected_test))
    all_rows=[]
    for seed in plan["seeds"]:
        source_dir=root/"warmup"/f"seed_{seed}"/"A"
        check(f"{seed}: source warmup complete",checked_complete(source_dir))
        with np.load(source_dir/"samples.npz") as z: source={k:z[k] for k in z.files}
        ids,positions,decisions=archive_from_encounters(source["encounters"][:,0],c["archive_capacity"],seed)
        check(f"{seed}: reservoir provenance",np.array_equal(ids,source["archive"]) and
              np.array_equal(positions,source["archive_positions"]) and np.array_equal(decisions,source["reservoir_decisions"]))
        check(f"{seed}: warmup schedule dimensions",source["encounters"].shape==(c["warmup_rounds"],10,c["samples_per_round"]))
        source_hash=state_digest(torch.load(source_dir/"state.pt",map_location="cpu",weights_only=True))
        with np.load(root/"splits"/f"seed_{seed}.npz") as z: split={k:z[k] for k in z.files}
        expected_train,expected_validation=split_train(labels,c["validation_per_class"],seed)
        expected_a,expected_b=regional_indices(labels,expected_train,seed)
        check(f"{seed}: split reconstruction",all(np.array_equal(split[k],v) for k,v in (
            ("train",expected_train),("validation",expected_validation),("region_A",expected_a),("region_B",expected_b))))
        pools_a=class_pools(labels,expected_a,10,seed)
        expected_warmup=schedule(pools_a,np.full(10,.1),seed,c["warmup_rounds"],c["samples_per_round"],range(10),"warmup")
        check(f"{seed}: actual source encounter schedule",np.array_equal(source["encounters"],expected_warmup))
        check(f"{seed}: source memory excludes validation",not set(ids)&set(split["validation"]) and set(ids)<=set(split["region_A"]))
        check(f"{seed}: regional identities disjoint",not set(split["region_A"])&set(split["region_B"]))
        for cond in plan["conditions"]:
            name=cond["name"]; key=f"{seed}/{name}"
            directory=root/"groups"/f"seed_{seed}_{name}"
            check(key+": group hashes",checked_complete(directory))
            resident_dir=source_dir if name=="stay" else root/"warmup"/f"seed_{seed}"/name
            check(key+": regional warmup hashes",checked_complete(resident_dir))
            b0_hash=state_digest(torch.load(resident_dir/"state.pt",map_location="cpu",weights_only=True))
            with np.load(directory/"samples.npz") as z: samples={k:z[k] for k in z.files}
            check(key+": matching actual source archive",np.array_equal(samples["archive"],ids))
            check(key+": first batch only",np.array_equal(samples["destination_probe"],samples["training"][0,0]))
            train_ids=samples["training"]
            check(key+": shape/budget",train_ids.shape==(c["rounds"],10,c["samples_per_round"]))
            allowed=split["region_A"] if name=="stay" else split["region_B"]
            pools=class_pools(labels,allowed,10,seed)
            expected_samples=schedule(pools,prior(cond,c["label_target"]),seed,c["rounds"],c["samples_per_round"],range(10),"destination")
            check(key+": reconstructed training stream",np.array_equal(train_ids,expected_samples))
            check(key+": matching evaluation images",np.array_equal(samples["test"],partition["active"]))
            with np.load(resident_dir/"samples.npz") as z: resident_encounters=z["encounters"]
            expected_resident=schedule(pools,prior(cond,c["label_target"]),seed,c["warmup_rounds"],c["samples_per_round"],range(10),"warmup")
            check(key+": resident warmup schedule",np.array_equal(resident_encounters,expected_resident))
            check(key+": regional sample membership",set(train_ids.ravel())<=set(allowed))
            check(key+": focal-resident isolation",not set(train_ids[:,0].ravel())&set(train_ids[:,1:].ravel()))
            access=json.loads((directory/"feature_access.json").read_text())
            check(key+": arrival-only input manifest",
                access["cutoff"]=="arrival_before_first_destination_update" and access["regional_checkpoint"]=="b0" and
                not access["test_access"] and not access["later_broadcast_access"] and
                access["source_checkpoint_digest"]==source_hash and access["regional_checkpoint_digest"]==b0_hash and
                access["source_observations"]==len(ids) and access["destination_observations"]==c["samples_per_round"])
            features=json.loads((directory/"features.json").read_text())
            check(key+": feature grid",len(features)==len(c["alphas"]) and {f["alpha"] for f in features}==set(c["alphas"]))
            flookup={f["alpha"]:f for f in features}
            check(key+": finite observed features",all(v is None or np.isfinite(v) for f in features for v in f.values()))
            metrics=read_csv(directory/"metrics.csv")
            idx={(float(r["alpha"]),int(r["round"]),r["stage"],int(r["test_region"])):r for r in metrics}
            check(key+": metric grid",len(idx)==len(metrics)==len(c["alphas"])*2*(1+3*c["rounds"]))
            check(key+": metric values",all(np.isfinite(float(r[k])) for r in metrics for k in ("accuracy","loss","macro_accuracy")))
            broadcasts={(int(r["round"]),int(r["test_region"])):r for r in read_csv(directory/"broadcast_metrics.csv")}
            budget=read_csv(directory/"budget.csv")
            bidx={(float(r["alpha"]),int(r["round"])):r for r in budget}
            check(key+": budget grid",len(bidx)==len(budget)==len(c["alphas"])*c["rounds"])
            def val(a,h,stage,region,metric="accuracy"): return float(idx[a,h,stage,region][metric])
            for h in range(1,c["rounds"]+1):
                digest=hashlib.sha256(train_ids[h-1,0].tobytes()).hexdigest()
                check(f"{key}: paired stream {h}",len({bidx[a,h]["broadcast_hash"] for a in c["alphas"]})==1 and
                      all(bidx[a,h]["sample_hash"]==digest for a in c["alphas"]))
                check(f"{key}: budgets {h}",all(int(bidx[a,h]["focal_examples"])==c["samples_per_round"] and
                      int(bidx[a,h]["resident_examples"])==9*c["samples_per_round"] and
                      int(bidx[a,h]["focal_steps"])==c["samples_per_round"]//c["batch_size"] and
                      int(bidx[a,h]["resident_steps"])==9*c["samples_per_round"]//c["batch_size"] for a in c["alphas"]))
                for reg in (0,1):
                    for metric in ("accuracy","loss","macro_accuracy"):
                        check(f"{key}: endpoints {h}/{reg}/{metric}",
                              np.isclose(val(0,h,"post",reg,metric),val(0,h,"local",reg,metric),rtol=0,atol=1e-7) and
                              np.isclose(val(1,h,"post",reg,metric),float(broadcasts[h,reg][metric]),rtol=0,atol=1e-7))
                        check(f"{key}: continuity {h}/{reg}/{metric}",all(
                            np.isclose(val(a,h,"pre",reg,metric),val(a,h-1,"post" if h>1 else "arrival",reg,metric),
                                       rtol=0,atol=1e-7) for a in c["alphas"]))
            for a in c["alphas"]:
                check(f"{key}: common arrival {a}",all(np.isclose(val(a,0,"arrival",reg),val(0,0,"arrival",reg)) for reg in (0,1)))
                for h in c["horizons"]:
                    C=100*(val(0,h,"post",0)-val(a,h,"post",0))
                    G=100*(val(a,h,"post",1)-val(0,h,"post",1))
                    all_rows.append({"seed":seed,"condition":name,"family":cond["family"],"amount":cond["amount"],
                        "horizon":h,**flookup[a],"C":C,"G":G,
                        "source_departure_pct":100*val(a,0,"arrival",0),
                        "source_final_pct":100*val(a,h,"post",0),
                        "destination_final_pct":100*val(a,h,"post",1),
                        "raw_source_loss_pp":100*(val(a,0,"arrival",0)-val(a,h,"post",0))})
    lookup={(r["seed"],r["condition"],r["alpha"],r["horizon"]):r for r in all_rows}
    for r in all_rows:
        stationary=lookup[r["seed"],"stay",r["alpha"],r["horizon"]]
        r["stationary_adjusted_C"]=r["C"]-stationary["C"]
        r["excess_retention_loss_pp"]=r["raw_source_loss_pp"]-stationary["raw_source_loss_pp"]
    return manifest,all_rows,checks
