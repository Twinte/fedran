import copy
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from pilot.core import clone_state, fixed_test_indices
from robustness.run import new_test_indices
from prediction.core import (conditions, prior, archive_from_encounters, evaluation_indices,
                             schedule, validate_config)
from prediction.features import arrival_features, spot_score
from prediction.regression import (BASE, REGIONAL, GEOMETRY, design, balanced_weights, fit_ridge,
    ridge_predict, nested_predictions, precision_plan, fit, predict)
from prediction.io import save_json, mark_complete, sources

ROOT=Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT/"prediction_config.json").read_text())


def synthetic_rows():
    rows=[]
    for seed in (101,202,303,404):
        for fi,family in enumerate(("noise","blur","label")):
            for level in (1,2):
                for alpha in (.1,1.):
                    value=fi+level+seed/1000
                    features={k:value*(i+1)/10 for i,k in enumerate(BASE+REGIONAL+GEOMETRY)}
                    rows.append({"seed":seed,"family":family,"condition":f"{family}_{level}",
                        "alpha":alpha,"horizon":30,"C":2*value*alpha,"G":value-alpha,
                        "spot_score":.1*value,**features})
    return rows


def test_grid_seeds_and_label_priors():
    c=config();validate_config(c)
    assert len(conditions(c["development_levels"]))*len(c["development_seeds"])*len(c["alphas"])==440
    assert len(conditions(c["evaluation_levels"]))==8
    for cond in conditions(c["development_levels"]):
        q=prior(cond,c["label_target"])
        assert np.isclose(q.sum(),1)
        assert (q>0).all()
        expected=.4*cond["amount"] if cond["family"]=="label" else 0
        assert .5*np.abs(q-.1).sum()==pytest.approx(expected)
    for changes in ({"development_seeds":[11,22,33,44]},
                    {"alphas":[0,.1,.1,1]}, {"horizons":[31]},
                    {"development_levels":{"noise":[0],"blur":[1],"label":[.5]}}):
        with pytest.raises(ValueError):validate_config({**c,**changes})


def test_reserved_images_exclude_both_preliminary_test_subsets():
    labels=np.repeat(np.arange(10),1000)
    chosen=evaluation_indices(labels,100,9242026)
    assert len(set(chosen))==1000
    assert not set(chosen)&set(fixed_test_indices(labels,100))
    assert not set(chosen)&set(new_test_indices(labels,100))
    np.testing.assert_array_equal(np.bincount(labels[chosen]),np.full(10,100))


def test_archive_decisions_reconstruct_only_encountered_observations():
    encounters=np.arange(500).reshape(10,50)
    ids,positions,decisions=archive_from_encounters(encounters,20,101)
    replay=np.full(20,-1)
    for i,slot in enumerate(decisions):
        if slot>=0: replay[slot]=i
    np.testing.assert_array_equal(replay,positions)
    np.testing.assert_array_equal(ids,encounters.ravel()[positions])
    assert len(set(positions))==20 and max(positions)>=20
    a,b,c=archive_from_encounters(encounters,20,101)
    np.testing.assert_array_equal(ids,a)


def test_schedules_couple_treatments_and_separate_slots():
    pools=[[np.arange(slot*1000+k*50,slot*1000+k*50+20) for k in range(10)] for slot in range(10)]
    stream=schedule(pools,np.full(10,.1),101,3,20,range(10),"destination")
    np.testing.assert_array_equal(stream,schedule(pools,np.full(10,.1),101,3,20,range(10),"destination"))
    assert not set(stream[:,0].ravel())&set(stream[:,1:].ravel())


def test_arrival_probe_and_spot_match_direct_sgd_without_mutation(monkeypatch):
    import prediction.features as features
    monkeypatch.setattr(features,"pooled_mmd",lambda a,b:{"pooled_rgb_mmd":.25})
    torch.manual_seed(7)
    model=torch.nn.Linear(3,10)
    source=clone_state(dict(model.named_parameters()))
    regional={k:v+.2 for k,v in source.items()}
    old_x,old_y=torch.randn(20,3),torch.arange(20)%10
    new_x,new_y=torch.randn(8,3),torch.arange(8)
    source_copy=clone_state(source)
    rows=arrival_features(model,source,regional,old_x,old_y,new_x,new_y,[0,.3,1],.01,2)
    manual=torch.nn.Linear(3,10);manual.load_state_dict(source)
    optimizer=torch.optim.SGD(manual.parameters(),lr=.01)
    optimizer.zero_grad()
    torch.nn.functional.cross_entropy(manual(new_x[:2]),new_y[:2]).backward()
    optimizer.step()
    denominator=float(torch.nn.functional.cross_entropy(model(old_x),old_y).detach())
    numerator=float(torch.nn.functional.cross_entropy(manual(new_x[2:4]),new_y[2:4]).detach())
    assert rows[0]["spot_score"]==pytest.approx(1-numerator/denominator,abs=1e-6)
    assert rows[0]["mix_source_delta"]==pytest.approx(0,abs=1e-7)
    # Regional values can change P2 but must not affect P1 inputs.
    changed=arrival_features(model,source,source,old_x,old_y,new_x,new_y,[0,.3,1],.01,2)
    for key in BASE:
        assert rows[1][key]==pytest.approx(changed[1][key])
    for k in source: assert torch.equal(source[k],source_copy[k])
    assert spot_score(2,3)==pytest.approx(np.exp(-.5))
    with pytest.raises(ValueError):spot_score(0,2)


def test_design_ignores_family_condition_targets_and_later_outcomes():
    rows=synthetic_rows()
    altered=copy.deepcopy(rows)
    for r in altered:r.update(family="leak",condition="different",C=1e9,G=-1e9,round_30_accuracy=999)
    for name in ("P1","P2","P3","SPOT"):
        np.testing.assert_array_equal(design(rows,name)[0],design(altered,name)[0])


def test_balancing_is_over_seeds_families_and_conditions():
    rows=synthetic_rows()
    rows.extend([dict(rows[0]) for _ in range(5)])
    w=balanced_weights(rows)
    assert w.sum()==pytest.approx(1)
    for seed in (101,202,303,404):
        assert sum(v for r,v in zip(rows,w) if r["seed"]==seed)==pytest.approx(.25)
    for family in ("noise","blur","label"):
        assert sum(v for r,v in zip(rows,w) if r["family"]==family)==pytest.approx(1/3)


def test_weighted_ridge_matches_augmented_least_squares():
    rng=np.random.default_rng(10)
    x=rng.normal(size=(25,5));x[0,1]=np.nan;x[:,4]=3
    y=rng.normal(size=25);w=np.arange(1,26,dtype=float);w/=w.sum()
    penalty=.1
    result=fit_ridge(x,y,penalty,w)
    filled=np.where(np.isnan(x),np.asarray(result["means"]),x)
    z=(filled-result["means"])/result["scale"]
    augmented=np.vstack([z*np.sqrt(w[:,None]),np.sqrt(penalty)*np.eye(5)])
    target=np.concatenate([(y-w@y)*np.sqrt(w),np.zeros(5)])
    beta=np.linalg.lstsq(augmented,target,rcond=None)[0]
    np.testing.assert_allclose(result["coefficients"],beta,atol=1e-10)
    np.testing.assert_allclose(ridge_predict(result,x),z@beta+w@y,atol=1e-10)


def test_nested_folds_do_not_see_held_out_targets_or_features():
    rows=synthetic_rows()
    first,audit=nested_predictions(rows,"P1","C",[.01,1])
    altered=copy.deepcopy(rows)
    for r in altered:
        if r["seed"]==404:r["C"]=1e6
    second,audit2=nested_predictions(altered,"P1","C",[.01,1])
    p1=[r["predicted"] for r in first if r["seed"]==404]
    p2=[r["predicted"] for r in second if r["seed"]==404]
    np.testing.assert_array_equal(p1,p2)
    for fold in audit:
        assert fold["outer_seed"] not in fold["training_seeds"]
        assert fold["outer_seed"] not in fold["inner_validation_seeds"]
    extreme=copy.deepcopy(rows)
    for r in extreme:
        if r["seed"]==404:r["source_loss"]=1e12
    _,audit3=nested_predictions(extreme,"P1","C",[.01,1])
    a=next(f for f in audit if f["outer_seed"]==404)["preprocessing"]
    b=next(f for f in audit3 if f["outer_seed"]==404)["preprocessing"]
    assert a==b


def test_serialized_forecast_and_alpha_zero_identity():
    rows=synthetic_rows()
    for name in ("P0","P1","P2","P3","SPOT"):
        model=fit(rows,name,"C",None if name=="P0" else .1)
        frozen=json.loads(json.dumps(model))
        np.testing.assert_array_equal(predict(model,rows),predict(frozen,rows))
        zero=[{**rows[0],"alpha":0}]
        assert predict(frozen,zero)[0]==0


def test_precision_rule_obeys_cap_and_does_not_select_by_mean_gain():
    rule=config()["precision"]
    small=[.1,.2,.1,.2,.1,.2,.1,.2]
    positive=precision_plan(small,rule)
    negative=precision_plan([x-100 for x in small],rule)
    assert positive["selected_n"]==negative["selected_n"]==12
    assert precision_plan([-100,100]*4,rule)["selected_n"] is None


def test_freeze_rejects_modified_models_and_does_not_launch(tmp_path,monkeypatch):
    import prediction.audit as audits
    from prediction.freeze import freeze,verify_frozen
    c=config()
    manifest={"stage":"development","config":c,"source":sources()}
    save_json(tmp_path/"manifest.json",manifest)
    (tmp_path/"test_partition.npz").write_bytes(b"test partition")
    out=tmp_path/"analysis";out.mkdir()
    save_json(out/"models.json",{"example":{"coefficients":[1,2]}})
    save_json(out/"precision_plan.json",{"within_cap":True,"selected_n":12})
    mark_complete(out,["models.json","precision_plan.json"])
    monkeypatch.setattr(audits,"audit",lambda root:(manifest,[],[]))
    plan=freeze(tmp_path)
    assert plan["n_seeds"]==12 and plan["focal_trajectories"]==480
    assert verify_frozen(tmp_path)==plan
    assert not (tmp_path/"groups").exists()
    (tmp_path/"frozen"/"models.json").write_text("{}")
    with pytest.raises(RuntimeError,match="changed"):verify_frozen(tmp_path)
