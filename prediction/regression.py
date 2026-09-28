"""Grouped, balanced regression. Feature names are an explicit leakage barrier."""
from __future__ import annotations
from collections import Counter
import numpy as np
from scipy.stats import t

BASE=("empirical_label_tv","mmd","source_loss","arrival_loss","local_probe_delta")
REGIONAL=("regional_source_loss","regional_destination_loss","mix_source_delta","mix_destination_delta")
GEOMETRY=("relative_displacement","source_grad_norm","destination_grad_norm",
          "gradient_cosine","gradient_low_norm","delta_source_cosine","delta_source_low_norm",
          "delta_destination_cosine","delta_destination_low_norm")
FEATURES={"P1":BASE,"P2":BASE+REGIONAL,"P3":BASE+REGIONAL+GEOMETRY,"SPOT":("spot_score",)}


def design(rows, model):
    names=["alpha","alpha_squared"]+list(FEATURES[model])+["alpha*"+k for k in FEATURES[model]]
    values=[]
    for row in rows:
        a=float(row["alpha"])
        x=[float(row[k]) if row[k] is not None else np.nan for k in FEATURES[model]]
        values.append([a,a*a]+x+[a*v for v in x])
    return np.asarray(values,dtype=float),names


def eligible(rows):
    return [r for r in rows if float(r["alpha"])>0 and r["family"]!="control"]


def balanced_weights(rows):
    if not rows: raise ValueError("No rows")
    seeds={r["seed"] for r in rows}
    families={s:{r["family"] for r in rows if r["seed"]==s} for s in seeds}
    conditions={(s,f):{r["condition"] for r in rows if r["seed"]==s and r["family"]==f}
                for s in seeds for f in families[s]}
    counts=Counter((r["seed"],r["family"],r["condition"]) for r in rows)
    return np.asarray([1/(len(seeds)*len(families[r["seed"]])*
        len(conditions[r["seed"],r["family"]])*counts[r["seed"],r["family"],r["condition"]]) for r in rows])


def fit_ridge(x,y,penalty,weights):
    """Weighted mean squared error + penalty*||beta||²; free intercept."""
    if penalty<=0 or not np.isfinite(x[~np.isnan(x)]).all():
        raise ValueError("Invalid ridge input")
    w=np.asarray(weights,dtype=float); w=w/w.sum()
    valid=~np.isnan(x)
    means=np.divide(np.where(valid,x,0).T@w,valid.T@w,out=np.zeros(x.shape[1]),where=(valid.T@w)>0)
    filled=np.where(valid,x,means)
    scale=np.sqrt(((filled-means)**2).T@w)
    scale=np.where(scale>1e-12,scale,1.)
    z=(filled-means)/scale
    intercept=float(w@y)
    beta=np.linalg.solve((z*w[:,None]).T@z+penalty*np.eye(x.shape[1]),z.T@(w*(y-intercept)))
    return {"means":means.tolist(),"scale":scale.tolist(),"coefficients":beta.tolist(),
            "intercept":intercept,"penalty":float(penalty)}


def ridge_predict(model,x):
    mean=np.asarray(model["means"])
    filled=np.where(np.isnan(x),mean,x)
    return ((filled-mean)/np.asarray(model["scale"]))@np.asarray(model["coefficients"])+model["intercept"]


def fit(rows,name,target,penalty=None):
    train=eligible(rows)
    if not train: raise ValueError("No shifted positive-alpha training rows")
    weights=balanced_weights(train)
    if name=="P0":
        means={}
        for alpha in sorted({float(r["alpha"]) for r in train}):
            subset=[r for r in train if float(r["alpha"])==alpha]
            means[str(alpha)]=float(np.dot(balanced_weights(subset),[r[target] for r in subset]))
        return {"model":name,"target":target,"alpha_means":means}
    x,names=design(train,name)
    result=fit_ridge(x,np.asarray([r[target] for r in train]),penalty,weights)
    return {**result,"model":name,"target":target,"columns":names}


def predict(model,rows):
    if model["model"]=="P0":
        return np.asarray([model["alpha_means"][str(float(r["alpha"]))] if float(r["alpha"]) else 0 for r in rows])
    x,names=design(rows,model["model"])
    if names!=model["columns"]: raise ValueError("Feature schema changed")
    result=ridge_predict(model,x)
    return np.where(np.asarray([float(r["alpha"]) for r in rows])==0,0.,result)


def score(rows,predictions,target,squared=False):
    keep=np.asarray([float(r["alpha"])>0 and r["family"]!="control" for r in rows])
    subset=[r for r,ok in zip(rows,keep) if ok]
    errors=np.asarray(predictions)[keep]-np.asarray([r[target] for r in subset])
    value=float(balanced_weights(subset)@(errors**2 if squared else np.abs(errors)))
    return value**.5 if squared else value


def select_penalty(rows,name,target,penalties):
    if name=="P0": return None,[]
    seeds=sorted({r["seed"] for r in rows})
    if len(seeds)<2: raise ValueError("Grouped tuning needs at least two seeds")
    candidates=[]
    for penalty in penalties:
        losses=[]
        for held in seeds:
            train=[r for r in rows if r["seed"]!=held]
            valid=[r for r in rows if r["seed"]==held]
            losses.append(score(valid,predict(fit(train,name,target,penalty),valid),target))
        candidates.append({"penalty":penalty,"mae":float(np.mean(losses))})
    return min(candidates,key=lambda r:(r["mae"],-r["penalty"]))["penalty"],candidates


def nested_predictions(rows,name,target,penalties):
    seeds=sorted({r["seed"] for r in rows})
    if len(seeds)<4: raise ValueError("Nested leave-one-seed-out requires >=4 seeds")
    output,audit=[],[]
    for held in seeds:
        train=[r for r in rows if r["seed"]!=held]
        valid=[r for r in rows if r["seed"]==held]
        penalty,selection=select_penalty(train,name,target,penalties)
        model=fit(train,name,target,penalty)
        predictions=predict(model,valid)
        for row,value in zip(valid,predictions):
            output.append({**{k:row[k] for k in ("seed","condition","family","alpha","horizon")},
                           "model":name,"target":target,"observed":row[target],"predicted":float(value)})
        audit.append({"outer_seed":held,"training_seeds":sorted({r["seed"] for r in train}),
                      "inner_validation_seeds":sorted({r["seed"] for r in train}),
                      "penalty":penalty,"selection":selection,
                      "preprocessing":model})
    return output,audit


def precision_plan(differences,rule):
    if len(differences)<2: raise ValueError("Need seed-level differences")
    sd=float(np.std(differences,ddof=1))*rule["sd_multiplier"]
    candidates=[{"n":n,"half_width_pp":float(t.ppf(.975,n-1)*sd/np.sqrt(n))}
                for n in range(rule["min_seeds"],rule["max_seeds"]+1)]
    feasible=[x for x in candidates if x["half_width_pp"]<=rule["half_width_pp"]]
    return {"planning_sd":sd,"development_differences":list(map(float,differences)),
            "selected_n":feasible[0]["n"] if feasible else None,
            "within_cap":bool(feasible),"rule":rule,"candidates":candidates}
