"""Work 3 P3: alarm-triggered adaptation in the vehicular replay (docs/protocols/work3_p3.md).

Policies (configuration key main.policy; absent = VEDRA's continuous FedAvg, unchanged):
  continuous  every present vehicle uploads every round (VEDRA)
  frozen      no uploads after warm-up: regional models stay fixed ("never adapt")
  triggered   FedAlert's protocol: regional models stay fixed (monitoring) until the region's detector
              alarms; then for MITIGATION rounds the region's vehicles upload and the server aggregates
              (mitigation); then the region's detector baselines are rebuilt
  oracle      as triggered, with one mitigation per region starting at the true target round
              (onset, or earlier when >= 10 % of the region's trained vehicles are converted)
  always      every round is a mitigation round in both regions (upper reference: maximal adaptation)
During mitigation, vehicles of the region train with mitigation_lr and mitigation_epochs passes over the
round's examples (FedAlert's active-training phase); otherwise local training is VEDRA's. Downloads
and incorporation are VEDRA's under every policy.

Online detectors replay the offline definitions of detectors.d1_alarms (D1, FedAlert) and
detectors_ctx.d1c_alarms (D1c, context-aware) round by round. With rebaseline="at_alarm" they
reproduce the offline alarms exactly on a logged run (tests). In closed loop ("after_mitigation"),
baselines tied to the alarming region are discarded at the alarm and rebuilt only from rounds after
the mitigation, since the regional model changed during it (FedAlert recalibrates after recovery).

P3 evaluation: every EVAL_EVERY rounds, the personal model of every present vehicle is scored on a
fixed subset of its region's evaluation pool, labelled by the vehicle's own current rule (converted
vehicles: remapped labels), and each published regional model on the same subset under the region's
current rule.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch.func import functional_call, vmap

from pilot.core import stack_states

from .detectors import BURN_IN, QUIET, RECAL
from .detectors_ctx import CALIB as CALIB_CTX

CALIB_ORIG = 10
REGIONS = ("city street", "residential")
CLASSES = [0, 2, 3, 8, 9]
MITIGATION = 15                       # FedAlert recovery_duration
EVAL_EVERY, EVAL_SET, EVAL_CHUNK = 6, 512, 16
CONVERTED_SHARE = 0.10


class OnlineFedAlert:
    """FedAlert vehicle rules + server critical mass, one round at a time.

    context=False: D1 (one baseline per vehicle, first CALIB_ORIG trained rounds, every round evaluated).
    context=True:  D1c (one baseline per (vehicle, region), first CALIB_CTX synced rounds in the region,
                   only synced rounds evaluated, CUSUM restarted at each visit)."""

    def __init__(self, critical_mass: float, context: bool, rebaseline: str = "at_alarm",
                 z_thr: float = 1.8, delta: float = 0.05, h: float = 5.0, div_thr: float = 0.002):
        self.cm, self.context, self.rebaseline = critical_mass, context, rebaseline
        self.z_thr, self.delta, self.h, self.div_thr = z_thr, delta, h, div_thr
        self.state: dict = {}
        self.last_region: dict[int, str] = {}
        self.quiet = {g: -1 for g in REGIONS}
        self.hold: dict[str, int] = {g: -1 for g in REGIONS}    # rows of region g up to this round not used
        self.alarms: dict[str, list[int]] = {g: [] for g in REGIONS}

    def _key(self, v: int, g: str):
        return (v, g) if self.context else v

    def step(self, r: int, rows: list[dict]) -> list[str]:
        """rows: this round's trained vehicle-rounds (vehicle, region, synced_here, ce_loss, grad_norm,
        div_l2). Returns the regions that alarm at round r."""
        alerts = {g: [] for g in REGIONS}
        for row in sorted(rows, key=lambda x: x["vehicle"]):
            v, g = row["vehicle"], row["region"]
            new_visit = self.last_region.get(v) != g
            self.last_region[v] = g
            if self.context and not row["synced_here"]:
                continue
            if r <= self.hold[g]:
                continue
            s = self.state.setdefault(self._key(v, g), {"buf": [], "need": CALIB_CTX if self.context else CALIB_ORIG,
                                                         "base": None, "cpos": 0.0, "cneg": 0.0})
            if self.context and new_visit:
                s["cpos"], s["cneg"] = 0.0, 0.0
            loss, gn = row["ce_loss"], row["grad_norm"]
            if s["base"] is None:
                s["buf"].append((loss, gn))
                if len(s["buf"]) >= s["need"]:
                    a = np.array(s["buf"])
                    if self.context:
                        s["base"] = (a[:, 0].mean(), a[:, 1].mean(), a[:, 1].std() + 1e-6)
                    else:
                        s["base"] = (a[:, 0].mean(), a[:, 0].std() + 1e-6, a[:, 1].mean(), a[:, 1].std() + 1e-6)
                    s["buf"], s["cpos"], s["cneg"] = [], 0.0, 0.0
                continue
            if self.context:
                lm, gm, gs = s["base"]
            else:
                lm, _, gm, gs = s["base"]
            dev = loss - lm
            s["cpos"] = max(0.0, s["cpos"] + dev - self.delta)
            s["cneg"] = max(0.0, s["cneg"] - dev - self.delta)
            alert = (gn - gm) / gs > self.z_thr or max(s["cpos"], s["cneg"]) > self.h
            alerts[g].append((v, alert, row["div_l2"]))
        fired = []
        for g in REGIONS:
            a = alerts[g]
            if r < BURN_IN or r <= self.quiet[g] or not a:
                continue
            rate = np.mean([x[1] for x in a])
            alerted = [x for x in a if x[1]][:3]
            if rate >= self.cm and alerted and np.mean([x[2] for x in alerted]) > self.div_thr:
                fired.append(g)
                self.alarms[g].append(r)
                self.quiet[g] = r + QUIET
                if self.rebaseline == "at_alarm":
                    for v, _, _ in a:
                        self.state[self._key(v, g)].update({"base": None, "buf": [], "need": RECAL})
                else:                                           # after_mitigation (closed loop)
                    self.hold[g] = r + MITIGATION
                    keys = [k for k in self.state if (k[1] == g if self.context else k in {x[0] for x in a})]
                    for k in keys:
                        self.state[k].update({"base": None, "buf": [], "need": RECAL, "cpos": 0.0, "cneg": 0.0})
        return fired


class Policy:
    def __init__(self, spec: dict | None, onset_round: dict[str, int] | None = None):
        self.spec = spec or {}
        self.mode = self.spec.get("mode", "continuous")
        if self.mode not in ("continuous", "frozen", "triggered", "oracle", "always"):
            raise ValueError(f"unknown policy mode {self.mode}")
        # mitigation training (FedAlert's active-training phase): vehicles of a region in mitigation
        # train with this learning rate and this many passes over their round's examples
        self.mitigation_lr = self.spec.get("mitigation_lr")
        self.mitigation_epochs = int(self.spec.get("mitigation_epochs", 1))
        self.until = {g: -1 for g in REGIONS}               # uploads allowed in rounds <= until
        self.episodes: dict[str, list[int]] = {g: [] for g in REGIONS}
        self.detector = None
        if self.mode == "triggered":
            det = self.spec["detector"]
            self.detector = OnlineFedAlert(float(self.spec["tau"]), context=det == "D1c", rebaseline="after_mitigation")
        self.onset_round = onset_round or {}
        self.oracle_done = {g: False for g in REGIONS}

    def allows_upload(self, r: int, region: str) -> bool:
        if self.mode in ("continuous", "always"):
            return True
        if self.mode == "frozen":
            return False
        return r <= self.until[region]

    def mitigating(self, r: int, region: str) -> bool:
        """Region trains in mitigation mode at round r ("always": every round)."""
        if self.mode == "always":
            return True
        return self.mode in ("triggered", "oracle") and r <= self.until[region]

    def end_of_round(self, r: int, rows: list[dict], trained_converted: dict[str, tuple[int, int]]) -> None:
        """Decide mitigations that start at round r + 1."""
        starts = []
        if self.mode == "triggered":
            starts = self.detector.step(r, rows)
        elif self.mode == "oracle":
            for g in REGIONS:
                if self.oracle_done[g] or g not in self.onset_round:
                    continue
                n, conv = trained_converted.get(g, (0, 0))
                if r + 1 >= self.onset_round[g] or (r >= BURN_IN and n >= 5 and conv / n >= CONVERTED_SHARE):
                    starts.append(g)
                    self.oracle_done[g] = True
        for g in starts:
            self.episodes[g].append(r + 1)
            self.until[g] = r + MITIGATION

    def summary(self) -> dict:
        out = {"mode": self.mode, "spec": self.spec, "episodes": self.episodes, "mitigation_rounds": MITIGATION}
        if self.detector is not None:
            out["alarms"] = self.detector.alarms
        return out


class P3Evaluator:
    def __init__(self, model, pools: dict[str, dict], region_domain: dict[str, str], concept, seed_key: int):
        self.model = model
        self.sets = {}
        for g in REGIONS:
            pool = pools[region_domain[g]]
            order = np.random.default_rng(seed_key % 2**63).permutation(pool["size"])
            pick = torch.as_tensor(order[:EVAL_SET], device=pool["x"].device)
            self.sets[g] = (pool["x"][pick], pool["y"][pick])
        self.concept = concept
        self.rows = defaultdict(list)
        self.server_rows = defaultdict(list)

        def predict(p, x):
            return functional_call(model, p, (x,)).argmax(1)
        self._predict = vmap(predict, in_dims=(0, None))

    @staticmethod
    def _macro(pred: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
        correct = (pred == y)
        per = [float(correct[y == c].float().mean()) for c in CLASSES if bool((y == c).any())]
        return float(np.mean(per)), float(correct.float().mean())

    @torch.no_grad()
    def maybe_evaluate(self, r: int, t: float, present: dict, personal: dict, published: dict, index: dict) -> None:
        if r % EVAL_EVERY:
            return
        for g in REGIONS:
            x, y0 = self.sets[g]
            vehicles = [v for v, region in present.items() if region == g and v in personal]
            for k in range(0, len(vehicles), EVAL_CHUNK):
                chunk = vehicles[k:k + EVAL_CHUNK]
                preds = self._predict(stack_states([personal[v] for v in chunk]), x)
                for v, pred in zip(chunk, preds):
                    conv = v in self.concept.converted
                    y = self.concept.remap(y0) if conv else y0
                    macro, acc = self._macro(pred, y)
                    for key, val in (("round", r), ("vehicle", index[v]), ("region", g == "residential"),
                                     ("converted", conv), ("macro", macro), ("accuracy", acc)):
                        self.rows[key].append(val)
            pred = functional_call(self.model, published[g][1], (x,)).argmax(1)
            y = self.concept.remap(y0) if self.concept.active(g, t) else y0
            macro, acc = self._macro(pred, y)
            for key, val in (("round", r), ("region", g == "residential"), ("version", published[g][0]),
                             ("macro", macro), ("accuracy", acc)):
                self.server_rows[key].append(val)

    def save(self, out_dir) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "vehicle_eval.npz", **{k: np.asarray(v) for k, v in self.rows.items()})
        np.savez_compressed(out_dir / "server_eval.npz", **{k: np.asarray(v) for k, v in self.server_rows.items()})
