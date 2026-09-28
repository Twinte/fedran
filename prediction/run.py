"""Collect development/evaluation trajectories with arrival-only predictor inputs."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from pilot.core import (SmallCNN, load_cifar, image_domains, class_pools, clone_state,
                        evaluate, split_train, seed_for, mean_state, local_updates)
from robustness.core import regional_indices
from robustness.run import new_test_indices
from diagnostic.core import resident_step, intervene, state_digest
from diagnostic.run import validate_checkpoint
from .core import conditions, prior, transform, schedule, archive_from_encounters, evaluation_indices, validate_config
from .features import arrival_features
from .io import (ROOT, sha, save_json, csv_write, npz_write, pt_write, mark_complete,
                 checked_complete, lock, identity, output_path, initialize, assert_sources)


def load_config(path,smoke=False):
    path=Path(path).resolve()
    c=json.loads(path.read_text())
    for name in ("data_dir","reference_manifest","output_dir"):
        p=Path(c[name]); c[name]=str(p if p.is_absolute() else (path.parent/p).resolve())
    if smoke:
        c.update(smoke=True,development_seeds=c["development_seeds"][:4],warmup_rounds=2,
                 rounds=2,horizons=[1,2],samples_per_round=20,batch_size=10,archive_capacity=20,
                 evaluation_per_class=10,evaluation_seed_start=9001,output_dir=c["output_dir"]+"-smoke")
        c["development_levels"]={f:[values[-1]] for f,values in c["development_levels"].items()}
        c["evaluation_levels"]={f:[values[0]] for f,values in c["evaluation_levels"].items()}
        c["precision"]={**c["precision"],"min_seeds":2,"max_seeds":2}
    validate_config(c)
    return c


def warmup(c,root,seed,name,model,initial,domain,labels,pools,q):
    directory=root/"warmup"/f"seed_{seed}"/name
    directory.mkdir(parents=True,exist_ok=True)
    if checked_complete(directory):
        state=torch.load(directory/"state.pt",map_location=c["device"],weights_only=True)
        with np.load(directory/"samples.npz") as z:
            arrays={k:z[k] for k in z.files}
        validate_checkpoint(model,state)
        return state,arrays
    started=time.monotonic()
    ids=schedule(pools,q,seed,c["warmup_rounds"],c["samples_per_round"],range(10),"warmup")
    current=clone_state(initial)
    for batch in ids:
        idx=torch.as_tensor(batch,device=labels.device)
        current=mean_state(local_updates(model,[current]*10,domain[idx],labels[idx],
                                        c["batch_size"],c["warmup_learning_rate"]))
    archive,positions,decisions=archive_from_encounters(ids[:,0],c["archive_capacity"],seed)
    arrays={"encounters":ids,"archive":archive,"archive_positions":positions,"reservoir_decisions":decisions}
    npz_write(directory/"samples.npz",**arrays)
    pt_write(directory/"state.pt",clone_state(current,"cpu"))
    mark_complete(directory,["state.pt","samples.npz"],seconds=time.monotonic()-started,
                  seed=seed,name=name,rounds=c["warmup_rounds"])
    return current,arrays


def collect_group(c,root,stage,seed,condition,model,initial,source,source_samples,pools,domain,
                  clean,labels,images,test_images,test_labels,test_ids):
    name=condition["name"]
    directory=root/"groups"/f"seed_{seed}_{name}"
    directory.mkdir(parents=True,exist_ok=True)
    if checked_complete(directory):
        print("SKIP",directory.name,flush=True)
        return
    started=time.monotonic()
    q=prior(condition,c["label_target"])
    b0=source if name=="stay" else warmup(c,root,seed,name,model,initial,domain,labels,pools,q)[0]
    source_digest,b0_digest=state_digest(source),state_digest(b0)
    ids=schedule(pools,q,seed,c["rounds"],c["samples_per_round"],range(10),"destination")
    archive_ids=source_samples["archive"]
    archive=torch.as_tensor(archive_ids,device=labels.device)
    probe=torch.as_tensor(ids[0,0],device=labels.device)
    if set(ids[:,0].ravel())&set(ids[:,1:].ravel()):
        raise RuntimeError("Focal/resident sample overlap")
    feature_start=time.monotonic()
    if c["device"]=="cuda": torch.cuda.reset_peak_memory_stats()
    features=arrival_features(model,source,b0,clean[archive],labels[archive],
                              domain[probe],labels[probe],c["alphas"],c["learning_rate"],c["batch_size"])
    if c["device"]=="cuda": torch.cuda.synchronize()
    save_json(directory/"features.json",features)
    save_json(directory/"feature_access.json",{
        "cutoff":"arrival_before_first_destination_update","regional_checkpoint":"b0",
        "source_checkpoint_digest":source_digest,"regional_checkpoint_digest":b0_digest,
        "source_observations":len(archive),"destination_observations":len(probe),
        "test_access":False,"later_broadcast_access":False,
        "feature_seconds":time.monotonic()-feature_start,
        "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated() if c["device"]=="cuda" else None,
        "parameter_bytes":sum(x.numel()*x.element_size() for x in source.values()),
        "archive_image_bytes":len(archive)*3*32*32, "archive_label_bytes":len(archive)*8,
        "memory_note":"Image byte count assumes uint8; tensors, model copies and gradients require additional memory."})
    npz_write(directory/"samples.npz",training=ids,archive=archive_ids,
              archive_positions=source_samples["archive_positions"],destination_probe=ids[0,0],test=test_ids)
    # Feature files are finalized before the first destination resident update
    # and before any evaluation images are materialized.
    test_clean=image_domains(test_images[test_ids],0,0,c["device"])[0]
    test_dest=transform(test_images[test_ids],test_clean,condition,seed,"test",c["device"])
    test_y=torch.as_tensor(test_labels[test_ids],device=c["device"])
    tests=[test_clean,test_dest]; priors=[np.full(10,.1),q]
    def score(state):
        return [evaluate(model,state,tests[r],test_y,priors[r],c["eval_batch_size"]) for r in (0,1)]
    rows,broadcast_rows,budget,endpoints,broadcasts=[],[],[],[],[]
    def record(scores,r,stage_name,alpha):
        for reg in (0,1):
            rows.append({"alpha":alpha,"round":r,"stage":stage_name,"test_region":reg,**scores[reg]})
    states=[clone_state(source) for _ in c["alphas"]]
    previous=[score(source) for _ in states]
    for a,values in zip(c["alphas"],previous): record(values,0,"arrival",a)
    resident=clone_state(b0)
    for r,batch in enumerate(ids,1):
        for a,values in zip(c["alphas"],previous): record(values,r,"pre",a)
        ri=torch.as_tensor(batch[1:],device=labels.device)
        resident=resident_step(model,resident,domain[ri],labels[ri],c["batch_size"],c["learning_rate"])
        broadcast=clone_state(resident)
        broadcasts.append(clone_state(broadcast,"cpu"))
        broadcast_hash=state_digest(broadcast)
        bscore=score(broadcast)
        for reg in (0,1): broadcast_rows.append({"round":r,"test_region":reg,**bscore[reg]})
        fi=torch.as_tensor(batch[0],device=labels.device)
        local,states=intervene(model,states,torch.stack([domain[fi]]*len(states)),
            torch.stack([labels[fi]]*len(states)),broadcast,c["alphas"],c["batch_size"],c["learning_rate"])
        previous=[]
        for i,a in enumerate(c["alphas"]):
            loc,post=score(local[i]),score(states[i])
            record(loc,r,"local",a);record(post,r,"post",a);previous.append(post)
            if a in (0,1):
                expected=local[i] if a==0 else broadcast
                ok=all(torch.equal(states[i][k],expected[k]) for k in expected)
                if not ok: raise RuntimeError("Alpha endpoint identity failed")
                endpoints.append({"round":r,"alpha":a,"exact":ok})
            budget.append({"round":r,"alpha":a,"focal_examples":len(fi),"resident_examples":9*len(fi),
                           "focal_steps":len(fi)//c["batch_size"],"resident_steps":9*len(fi)//c["batch_size"],
                           "sample_hash":hashlib.sha256(batch[0].tobytes()).hexdigest(),"broadcast_hash":broadcast_hash})
        if broadcast_hash!=state_digest(resident):
            raise RuntimeError("Focal branch changed resident model")
    if source_digest!=state_digest(source) or b0_digest!=state_digest(b0):
        raise RuntimeError("Training mutated an arrival checkpoint")
    csv_write(directory/"metrics.csv",rows)
    csv_write(directory/"broadcast_metrics.csv",broadcast_rows)
    csv_write(directory/"budget.csv",budget)
    pt_write(directory/"broadcasts.pt",broadcasts)
    pt_write(directory/"final_vehicles.pt",{str(a):clone_state(s,"cpu") for a,s in zip(c["alphas"],states)})
    save_json(directory/"checks.json",{"endpoints":endpoints,"source_unchanged":True,"b0_unchanged":True,
                                      "no_focal_feedback":True})
    mark_complete(directory,["features.json","feature_access.json","samples.npz","metrics.csv",
        "broadcast_metrics.csv","budget.csv","broadcasts.pt","final_vehicles.pt","checks.json"],
        seed=seed,condition=condition,seconds=time.monotonic()-started)
    print(f"DONE {directory.name}: {time.monotonic()-started:.1f}s",flush=True)


def run(c,stage,development=None,dry_run=False):
    reference=json.loads(Path(c["reference_manifest"]).read_text())
    # Pin dataset bytes before training. The old manifest is a data reference,
    # not a source of warmups for this study.
    data=load_cifar(c["data_dir"])
    if data[-1]!=reference["data"]:
        raise RuntimeError("CIFAR files differ from the recorded data")
    frozen=None
    if stage=="evaluation":
        from .freeze import verify_frozen
        frozen=verify_frozen(development)
        dev_manifest=json.loads((development/"manifest.json").read_text())
        if dev_manifest["config"]!=c: raise RuntimeError("Evaluation configuration changed")
        seeds=frozen["seeds"]; levels=c["evaluation_levels"]
    else:
        seeds=c["development_seeds"]; levels=c["development_levels"]
    grid=conditions(levels)
    print(f"PLAN {stage}: {len(seeds)*len(grid)*len(c['alphas'])} focal trajectories, "
          f"{len(seeds)*len(grid)} resident streams and warmups; smoke={bool(c.get('smoke'))}",flush=True)
    if dry_run: return None
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    if c["device"]=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(c["threads"]);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    ident=identity(c,data[-1],stage,frozen)
    root=output_path(c,ident,stage)
    with lock(root):
        initialize(root,ident)
        if (root/"complete.json").exists(): checked_complete(root)
        print("OUTPUT",root,flush=True)
        images,y_np,test_images,test_labels,_=data
        dev_ids=new_test_indices(test_labels,100)
        reserved=evaluation_indices(test_labels,100,c["evaluation_selection_seed"])
        if c.get("smoke"):
            # Smoke evaluation never touches the scientifically reserved test set.
            chosen=np.concatenate([dev_ids[test_labels[dev_ids]==k][:c["evaluation_per_class"]] for k in range(10)])
        else: chosen=dev_ids if stage=="development" else reserved
        split_path=root/"test_partition.npz"
        if not split_path.exists():
            npz_write(split_path,development=dev_ids,reserved_evaluation=reserved,active=chosen,
                      training_labels=y_np,test_labels=test_labels)
        else:
            with np.load(split_path) as z:
                if not all(np.array_equal(z[k],v) for k,v in (
                    ("development",dev_ids),("reserved_evaluation",reserved),("active",chosen),
                    ("training_labels",y_np),("test_labels",test_labels))):
                    raise RuntimeError("Saved test partition changed")
        save_json(root/"plan.json",{"seeds":seeds,"conditions":grid,"alphas":c["alphas"],"horizons":c["horizons"]})
        labels=torch.as_tensor(y_np,device=c["device"])
        clean=image_domains(images,0,0,c["device"])[0]
        model=SmallCNN().to(c["device"]).eval()
        for seed in seeds:
            train,validation=split_train(y_np,c["validation_per_class"],seed)
            a,b=regional_indices(y_np,train,seed)
            split_dir=root/"splits";split_dir.mkdir(exist_ok=True)
            split_file=split_dir/f"seed_{seed}.npz"
            expected_split={"train":train,"validation":validation,"region_A":a,"region_B":b}
            if split_file.exists():
                with np.load(split_file) as z:
                    if not all(np.array_equal(z[k],v) for k,v in expected_split.items()):
                        raise RuntimeError("Saved seed split changed")
            else: npz_write(split_file,**expected_split)
            pools_a=class_pools(y_np,a,10,seed); pools_b=class_pools(y_np,b,10,seed)
            torch.manual_seed(seed_for(seed,"prediction_initialization"))
            initial=clone_state(dict(SmallCNN().to(c["device"]).named_parameters()))
            source,source_samples=warmup(c,root,seed,"A",model,initial,clean,labels,pools_a,np.full(10,.1))
            for condition in grid:
                dest=transform(images,clean,condition,seed,"train",c["device"])
                collect_group(c,root,stage,seed,condition,model,initial,source,source_samples,
                    pools_a if condition["name"]=="stay" else pools_b,dest,clean,labels,
                    images,test_images,test_labels,chosen)
        completed=["manifest.json","plan.json","test_partition.npz"]
        completed += [str(p.relative_to(root)) for p in sorted((root/"splits").glob("*.npz"))]
        completed += [str(p.relative_to(root)) for folder in ("warmup","groups")
                      for p in sorted((root/folder).rglob("complete.json"))]
        mark_complete(root,completed,stage=stage,smoke=bool(c.get("smoke")))
        print("FINISHED",root,flush=True)
    return root


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default=str(ROOT/"prediction_config.json"))
    parser.add_argument("--stage",choices=["development","evaluation"],default="development")
    parser.add_argument("--development",type=Path,help="completed development artifact for a frozen evaluation")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--fit",action="store_true",help="audit and fit/report development, or score frozen evaluation")
    args=parser.parse_args()
    if args.stage=="evaluation":
        if args.development is None: parser.error("--development is required for evaluation")
        args.development=args.development.resolve()
        c=json.loads((args.development/"manifest.json").read_text())["config"]
        if args.smoke and not c.get("smoke"): parser.error("Cannot turn a real development run into smoke evaluation")
        validate_config(c)
    else:
        if args.development is not None: parser.error("--development is only for evaluation")
        c=load_config(args.config,args.smoke)
    root=run(c,args.stage,args.development,args.dry_run)
    if root is not None and args.fit:
        from .analyze import analyze
        analyze(root)


if __name__=="__main__":
    main()
