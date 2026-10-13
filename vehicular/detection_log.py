"""Work 3 detection logging and concept-change injection
(docs/protocols/work3_drift_discrimination_plan.md, §4.3-4.4).

Logging never changes the simulation: it only reads states and batches. The
concept change (configuration key main.concept_change) does change it, by
design: converted vehicles train on remapped labels.

Concept change: {"map": {"3": 2}, "onset_s": {"city street": t, "residential": t2}}.
A vehicle converts (permanently) at the first round it is active in a region
whose onset has passed; from then on its training labels are remapped. A
region's RSU validation set is relabelled from that region's onset.

Logged per trained vehicle-round (signals of detectors D1, D3, D6, D7):
  ce_loss, grad_norm   plain cross-entropy of the pre-update personal model on its batch
                       and the norm of its gradient (FedAlert client signals)
  upd_norm             norm of the actual update (post - pre)
  div_l2               ||post - published model of the current region|| (FedAlert verification)
  bright               per-channel batch mean of the normalised inputs (input shift, D7)
  proto_sum, proto_n   per-class sums of softmax(published model of the region) over the
                       batch, by (trained) label, and label counts (FedDAA prototypes, D6)
  sketch               256-value random projection of the update (exchanged over V2V)
Per V2V contact in a round (D4, D5): cosine distance between the two vehicles'
latest updates, exact and from the sketches, with ages, regions, synced regions
and conversion flags. Per region and round (D2): loss / accuracy / supported-class
macro of the published model on the RSU validation set.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.func import functional_call, grad_and_value, vmap

from pilot.core import stack_states

CLASSES = [0, 2, 3, 8, 9]


class ConceptChange:
    def __init__(self, spec: dict | None):
        self.map = {int(k): int(v) for k, v in (spec or {}).get("map", {}).items()}
        self.onset = {k: float(v) for k, v in (spec or {}).get("onset_s", {}).items()}
        self.converted: dict[str, float] = {}

    def __bool__(self) -> bool:
        return bool(self.map)

    def observe(self, vehicle: str, region: str, t: float) -> None:
        if self.map and vehicle not in self.converted and t >= self.onset.get(region, math.inf):
            self.converted[vehicle] = t

    def active(self, region: str, t: float) -> bool:
        return bool(self.map) and t >= self.onset.get(region, math.inf)

    def remap(self, y: torch.Tensor) -> torch.Tensor:
        out = y.clone()
        for a, b in self.map.items():
            out[y == a] = b
        return out


def _flat(stacked: dict, keys: list[str]) -> torch.Tensor:
    return torch.cat([stacked[k].reshape(stacked[k].shape[0], -1) for k in keys], dim=1)


class DetectionLogger:
    def __init__(self, model, device: str, *, keys: list[str], cohort: list[str], contacts_file: Path,
                 rsu_pools: dict[str, dict], seed: int, sketch_dim: int = 256,
                 regions: tuple[str, ...] = ("city street", "residential")):
        self.model, self.device, self.keys = model, device, keys
        # Region codes in the logs: for VEDRA's two road-class regions a bool (True = residential),
        # exactly as in P1/P2 and P1/P2-bis; for any other region map the index into `regions`.
        default = tuple(regions) == ("city street", "residential")
        self.code = (lambda g: g == "residential") if default else (lambda g: regions.index(g))
        self.index = {v: k for k, v in enumerate(cohort)}
        n_params = sum(p.numel() for p in model.parameters())
        gen = torch.Generator().manual_seed(seed % 2**63)
        self.proj = (torch.randn(n_params, sketch_dim, generator=gen) / math.sqrt(sketch_dim)).to(device)
        self.latest: dict[str, tuple[int, torch.Tensor, torch.Tensor]] = {}   # vehicle -> (round, delta, sketch)
        self.rows = defaultdict(list)
        self.v2v = defaultdict(list)
        self.rsu = defaultdict(list)
        self.rsu_pools = rsu_pools
        table = pq.read_table(contacts_file, columns=["round", "a", "b", "distance_m", "state"])
        self.contacts = defaultdict(list)
        for r, a, b, d, s in zip(*(table[c].to_pylist() for c in ("round", "a", "b", "distance_m", "state"))):
            self.contacts[r].append((a, b, d, s))

        def ce(p, x, y):
            return torch.nn.functional.cross_entropy(functional_call(model, p, (x,)), y)
        self._ce_grad = vmap(grad_and_value(ce), in_dims=(0, 0, 0))

    @torch.no_grad()
    def _proto(self, state: dict, x: torch.Tensor, y: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        probs = torch.softmax(functional_call(self.model, state, (x,)), dim=1)
        sums = torch.zeros(10, 10, device=x.device).index_add_(0, y, probs)
        counts = torch.bincount(y, minlength=10)
        errors = int((probs.argmax(1) != y).sum())
        return sums.cpu().numpy(), counts.cpu().numpy(), errors

    def after_training(self, r: int, members: list[str], pre: list[dict], post: list[dict],
                       xs: torch.Tensor, ys: torch.Tensor, present: dict, synced: dict, published: dict,
                       converted: dict) -> None:
        pre_s, post_s = stack_states(pre), stack_states(post)
        grads, losses = self._ce_grad(pre_s, xs, ys)
        gnorm = _flat(grads, self.keys).norm(dim=1)
        delta = _flat(post_s, self.keys) - _flat(pre_s, self.keys)
        sketch = delta @ self.proj
        post_flat = _flat(post_s, self.keys)
        bright = xs.mean(dim=(1, 3, 4))
        for i, v in enumerate(members):
            region = present[v]
            pub = published[region][1]
            div = (post_flat[i] - torch.cat([pub[k].reshape(-1) for k in self.keys])).norm()
            ps, pn, errs = self._proto(pub, xs[i], ys[i])
            self.rows["round"].append(r)
            self.rows["vehicle"].append(self.index[v])
            self.rows["region"].append(self.code(region))
            self.rows["synced_here"].append(synced.get(v) == region)
            self.rows["converted"].append(v in converted)
            self.rows["ce_loss"].append(float(losses[i]))
            self.rows["grad_norm"].append(float(gnorm[i]))
            self.rows["upd_norm"].append(float(delta[i].norm()))
            self.rows["div_l2"].append(float(div))
            self.rows["bright"].append(bright[i].cpu().numpy())
            self.rows["proto_sum"].append(ps.astype(np.float32))
            self.rows["proto_n"].append(pn.astype(np.int16))
            self.rows["pub_errors"].append(errs)               # D8 (DDM): published model's errors on the batch
            self.rows["sketch"].append(sketch[i].cpu().numpy().astype(np.float16))
            # clone: a view would keep the whole group tensor alive on the GPU (memory leak)
            self.latest[v] = (r, delta[i].detach().clone(), sketch[i].detach().clone())

    @torch.no_grad()
    def after_round(self, r: int, present: dict, synced: dict, published: dict, converted: dict,
                    concept: ConceptChange, t: float, evaluate) -> None:
        for a, b, dist, state in self.contacts.get(r, ()):
            if a not in present or b not in present or a not in self.latest or b not in self.latest:
                continue
            (ra, da, sa), (rb, db, sb) = self.latest[a], self.latest[b]
            exact = float(torch.nn.functional.cosine_similarity(da, db, dim=0))
            approx = float(torch.nn.functional.cosine_similarity(sa, sb, dim=0))
            for k, val in (("round", r), ("a", self.index[a]), ("b", self.index[b]), ("cos_exact", 1 - exact),
                           ("cos_sketch", 1 - approx), ("age_a", r - ra), ("age_b", r - rb),
                           ("res_a", self.code(present[a])), ("res_b", self.code(present[b])),
                           ("synced_a", synced.get(a) == present[a]), ("synced_b", synced.get(b) == present[b]),
                           ("conv_a", a in converted), ("conv_b", b in converted), ("dist", dist), ("state", state)):
                self.v2v[k].append(val)
        for region, pool in self.rsu_pools.items():
            y = concept.remap(pool["y"]) if concept.active(region, t) else pool["y"]
            res = evaluate(self.model, published[region][1], {"x": pool["x"], "y": y})
            self.rsu["round"].append(r)
            self.rsu["residential"].append(self.code(region))
            self.rsu["loss"].append(res["loss"])
            self.rsu["accuracy"].append(res["accuracy"])
            self.rsu["supported_macro"].append(float(np.mean([res["class_correct"][c] / max(1, res["class_count"][c])
                                                              for c in CLASSES])))
            self.rsu["version"].append(published[region][0])

    def save(self, run_dir: Path, meta: dict) -> None:
        out = run_dir / "detection"
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "vehicle_rounds.npz", **{k: np.asarray(v) for k, v in self.rows.items()})
        np.savez_compressed(out / "v2v.npz", **{k: np.asarray(v) for k, v in self.v2v.items()})
        np.savez_compressed(out / "rsu.npz", **{k: np.asarray(v) for k, v in self.rsu.items()})
        (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
