"""Freeze a development-only evaluation plan and predictor snapshot."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .io import lock, save_json, checked_complete, mark_complete, sha, assert_sources


def verify_frozen(root):
    root=Path(root).resolve()
    manifest=json.loads((root/"manifest.json").read_text())
    assert_sources(manifest)
    if manifest["stage"]!="development": raise ValueError("Require a development artifact")
    if not checked_complete(root/"frozen"): raise RuntimeError("Freeze evaluation before collecting it")
    plan=json.loads((root/"frozen"/"plan.json").read_text())
    if sha(root/"manifest.json")!=plan["development_manifest_sha256"]:
        raise RuntimeError("Development manifest changed")
    if sha(root/"test_partition.npz")!=plan["test_partition_sha256"]:
        raise RuntimeError("Reserved evaluation partition changed")
    if sha(root/"analysis"/"complete.json")!=plan["analysis_completion_sha256"]:
        raise RuntimeError("Development analysis changed after freezing")
    if not checked_complete(root/"analysis"): raise RuntimeError("Development analysis incomplete")
    return plan


def freeze(root):
    root=Path(root).resolve()
    with lock(root):
        if (root/"frozen"/"complete.json").exists():
            plan=verify_frozen(root)
            print("ALREADY FROZEN",root/"frozen"/"plan.json")
            return plan
        from .audit import audit
        manifest,_,_=audit(root)
        if manifest["stage"]!="development": raise ValueError("Only development can be frozen")
        if not checked_complete(root/"analysis"): raise RuntimeError("Complete development fitting first")
        precision=json.loads((root/"analysis"/"precision_plan.json").read_text())
        if not precision["within_cap"] or precision["selected_n"] is None:
            raise RuntimeError("Precision target exceeds the seed cap; revise the design before evaluation")
        c=manifest["config"]
        n=precision["selected_n"]
        seeds=list(range(c["evaluation_seed_start"],c["evaluation_seed_start"]+n))
        if set(seeds)&set(c["development_seeds"]): raise RuntimeError("Overlapping seed blocks")
        plan={"development_artifact":str(root),"development_manifest_sha256":sha(root/"manifest.json"),
              "analysis_completion_sha256":sha(root/"analysis"/"complete.json"),
              "test_partition_sha256":sha(root/"test_partition.npz"),
              "models_sha256":sha(root/"analysis"/"models.json"),"seeds":seeds,
              "levels":c["evaluation_levels"],"horizons":c["horizons"],"alphas":c["alphas"],
              "n_seeds":n,"smoke":bool(c.get("smoke")),"precision":precision,
              "primary_target":"C","primary_horizon":max(c["horizons"]),
              "primary_comparison":"MAE(P1)-MAE(P2)","margin_pp":c["precision"]["meaningful_gain_pp"],
              "focal_trajectories":n*(2+sum(len(v) for v in c["evaluation_levels"].values()))*len(c["alphas"])}
        destination=root/"frozen";destination.mkdir(exist_ok=True)
        (destination/"models.json").write_bytes((root/"analysis"/"models.json").read_bytes())
        save_json(destination/"plan.json",plan)
        mark_complete(destination,["plan.json","models.json"])
        print("FROZEN",destination/"plan.json")
        print(f"EVALUATION PLAN: {n} seed blocks; {plan['focal_trajectories']} focal trajectories. Not launched.")
        return plan


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development",type=Path)
    freeze(parser.parse_args().development)


if __name__=="__main__":
    main()
