"""Arrival-only feature extraction: no test sets, later states or outcomes."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch.func import functional_call, grad
from pilot.core import pooled_mmd
from robustness.core import mix_states
from diagnostic.core import state_digest, vector_geometry


def empirical_loss(model, state, x, y):
    return torch.nn.functional.cross_entropy(functional_call(model,state,(x,)),y)


def spot_score(before, after, mu=1.):
    """SPOT normalized loss-ratio adaptation to a bounded old-task archive."""
    if before<=1e-12 or not math.isfinite(before) or not math.isfinite(after):
        raise ValueError("SPOT requires finite positive baseline loss")
    log_score=mu*(1-after/before)
    # Cross entropy is nonnegative, so log score <= mu. Underflow is valid.
    return math.exp(log_score)


def arrival_features(model, source, regional, source_x, source_y, dest_x, dest_y, alphas, rate, batch_size):
    source_hash, regional_hash=state_digest(source),state_digest(regional)
    def loss(p,x,y): return empirical_loss(model,p,x,y)
    with torch.no_grad():
        la=float(loss(source,source_x,source_y))
        lb=float(loss(source,dest_x,dest_y))
        ra=float(loss(regional,source_x,source_y))
        rb=float(loss(regional,dest_x,dest_y))
    ga=grad(loss)(source,source_x,source_y)
    gb=grad(loss)(source,dest_x,dest_y)
    temporary={k:(source[k]-rate*gb[k]).detach() for k in source}
    with torch.no_grad():
        la_after=float(loss(temporary,source_x,source_y))
    delta={k:regional[k]-source[k] for k in source}
    geometry=vector_geometry(ga,gb)
    delta_a=vector_geometry(delta,ga)
    delta_b=vector_geometry(delta,gb)
    source_norm=sum(v.double().square().sum() for v in source.values()).sqrt()
    qa=np.bincount(source_y.cpu().numpy(),minlength=10)/len(source_y)
    qb=np.bincount(dest_y.cpu().numpy(),minlength=10)/len(dest_y)
    if len(dest_y)<2*batch_size:
        raise ValueError("SPOT arrival adaptation needs two minibatches in the available first batch")
    first_grad=grad(loss)(source,dest_x[:batch_size],dest_y[:batch_size])
    first_step={k:(source[k]-rate*first_grad[k]).detach() for k in source}
    with torch.no_grad():
        next_loss=float(loss(first_step,dest_x[batch_size:2*batch_size],dest_y[batch_size:2*batch_size]))
    common={"empirical_label_tv":float(.5*np.abs(qa-qb).sum()),
        "mmd":pooled_mmd(source_x,dest_x)["pooled_rgb_mmd"],
        "source_loss":la,"arrival_loss":lb,"local_probe_delta":la_after-la,
        "spot_score":1-next_loss/la, "spot_archive_score":spot_score(la,la_after),
        "regional_source_loss":ra,"regional_destination_loss":rb,
        "relative_displacement":float(delta_a["first_norm"]/(float(source_norm)+1e-12)),
        "source_grad_norm":geometry["first_norm"],"destination_grad_norm":geometry["second_norm"],
        "gradient_cosine":geometry["cosine"],"gradient_low_norm":float(geometry["low_norm"]),
        "delta_source_cosine":delta_a["cosine"],"delta_source_low_norm":float(delta_a["low_norm"]),
        "delta_destination_cosine":delta_b["cosine"],"delta_destination_low_norm":float(delta_b["low_norm"])}
    rows=[]
    for alpha in alphas:
        mixed=mix_states(source,regional,alpha)
        with torch.no_grad():
            mixed_a=float(loss(mixed,source_x,source_y))
            mixed_b=float(loss(mixed,dest_x,dest_y))
        rows.append({"alpha":alpha,**common,"mix_source_delta":mixed_a-la,"mix_destination_delta":mixed_b-lb})
    if state_digest(source)!=source_hash or state_digest(regional)!=regional_hash:
        raise RuntimeError("Arrival feature extraction mutated a checkpoint")
    return rows
