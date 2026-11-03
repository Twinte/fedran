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
  flash       detection-free baseline: Flash (Panchal et al., ICML 2023); every vehicle uploads every
              round, trains with Flash's client early stopping, and each regional server applies Flash's
              drift-aware adaptive step to the aggregated model
Triggered detectors: D1 (FedAlert), D1c (context-aware FedAlert), D2 (Page-Hinkley on the published
model's loss on the region's labelled RSU set).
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

from collections import defaultdict, deque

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
A1_MIN_ROWS = 20                      # work 4 A1: vehicle-rounds needed for a population error rate
HALF = 7                              # work 4 A1 "trend" rule: rounds at each end of a chunk


class OnlineFedAlert:
    """FedAlert vehicle rules + server critical mass, one round at a time.

    context=False: D1 (one baseline per vehicle, first CALIB_ORIG trained rounds, every round evaluated).
    context=True:  D1c (one baseline per (vehicle, region), first CALIB_CTX synced rounds in the region,
                   only synced rounds evaluated, CUSUM restarted at each visit)."""

    def __init__(self, critical_mass: float, context: bool, rebaseline: str = "at_alarm", regions=REGIONS,
                 z_thr: float = 1.8, delta: float = 0.05, h: float = 5.0, div_thr: float = 0.002, min_reporters: int = 0):
        self.cm, self.context, self.rebaseline = critical_mass, context, rebaseline
        # minimum number of reporting vehicles before the critical-mass rule can fire (0 = FedAlert as
        # published; the strengthened study sets 5 for D1c, since one or two reporters in a quiet region
        # make the alert rate 0 or 1)
        self.min_reporters = min_reporters
        self.regions = tuple(regions)
        self.z_thr, self.delta, self.h, self.div_thr = z_thr, delta, h, div_thr
        self.state: dict = {}
        self.last_region: dict[int, str] = {}
        self.quiet = {g: -1 for g in self.regions}
        self.hold: dict[str, int] = {g: -1 for g in self.regions}    # rows of region g up to this round not used
        self.alarms: dict[str, list[int]] = {g: [] for g in self.regions}

    def _key(self, v: int, g: str):
        return (v, g) if self.context else v

    def step(self, r: int, rows: list[dict]) -> list[str]:
        """rows: this round's trained vehicle-rounds (vehicle, region, synced_here, ce_loss, grad_norm,
        div_l2). Returns the regions that alarm at round r."""
        alerts = {g: [] for g in self.regions}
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
        for g in self.regions:
            a = alerts[g]
            if r < BURN_IN or r <= self.quiet[g] or not a or len(a) < self.min_reporters:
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
                    self.hold[g] = r + MITIGATION + getattr(self, "extra_hold", 0)   # + validation period
                    keys = [k for k in self.state if (k[1] == g if self.context else k in {x[0] for x in a})]
                    for k in keys:
                        self.state[k].update({"base": None, "buf": [], "need": RECAL, "cpos": 0.0, "cneg": 0.0})
        return fired

    def external_start(self, r: int, g: str, hold_until: int) -> None:
        """Work 4 A1: a mitigation of region g started by the policy (re-adaptation), not by an alarm here:
        the region's detector holds and re-baselines as after its own alarm (context baselines only)."""
        self.quiet[g] = max(self.quiet[g], r + QUIET)
        self.hold[g] = max(self.hold[g], hold_until)
        if self.context:
            for k in [k for k in self.state if k[1] == g]:
                self.state[k].update({"base": None, "buf": [], "need": RECAL, "cpos": 0.0, "cneg": 0.0})


class OnlinePageHinkley:
    """D2 (detectors.ph_alarms) one round at a time, per region, on the published model's loss on the
    region's RSU set. delta = 0.1 x SD of the burn-in losses; the test is replayed over the burn-in at its
    end (no alarms are possible earlier, so this equals the offline definition). Closed loop: at an alarm
    the test restarts after the mitigation."""

    def __init__(self, lam: float, rebaseline: str = "at_alarm", regions=REGIONS):
        self.regions = tuple(regions)
        self.lam, self.rebaseline = lam, rebaseline
        self.hist = {g: [] for g in self.regions}
        self.delta = {g: None for g in self.regions}
        self.st = {g: [0, 0.0, 0.0, 0.0] for g in self.regions}           # n, mean, m, mmin
        self.quiet = {g: -1 for g in self.regions}
        self.hold = {g: -1 for g in self.regions}
        self.alarms: dict[str, list[int]] = {g: [] for g in self.regions}

    def _update(self, g: str, x: float) -> None:
        s = self.st[g]
        s[0] += 1
        s[1] += (x - s[1]) / s[0]
        s[2] += x - s[1] - self.delta[g]
        s[3] = min(s[3], s[2])

    def step(self, r: int, losses: dict[str, float]) -> list[str]:
        fired = []
        for g in self.regions:
            x = losses.get(g)
            if x is None or np.isnan(x):
                continue
            if r < BURN_IN:
                self.hist[g].append(x)
                continue
            if self.delta[g] is None:                       # first round after burn-in: replay it
                self.delta[g] = 0.1 * ((float(np.std(self.hist[g])) if self.hist[g] else 0.0) + 1e-9)
                for y in self.hist[g]:
                    self._update(g, y)
            if r <= self.hold[g]:
                continue
            self._update(g, x)
            s = self.st[g]
            if r > self.quiet[g] and s[2] - s[3] > self.lam:
                fired.append(g)
                self.alarms[g].append(r)
                self.quiet[g] = r + QUIET
                self.st[g] = [0, 0.0, 0.0, 0.0]
                if self.rebaseline != "at_alarm":
                    self.hold[g] = r + MITIGATION + getattr(self, "extra_hold", 0)   # + validation period
        return fired


class OnlineDDM:
    """D8 (detectors.ddm_alarms) one round at a time per region, on the published model's errors on the
    region's trained vehicles' batches. Closed loop: at an alarm the test restarts after the mitigation."""

    def __init__(self, lam: float, rebaseline: str = "at_alarm", regions=REGIONS):
        from .detectors import DDM_MIN_N
        self.lam, self.rebaseline, self.regions, self.min_n = lam, rebaseline, tuple(regions), DDM_MIN_N
        self.st = {g: [0.0, 0.0, np.inf, None, None] for g in self.regions}    # E, N, best, pmin, smin
        self.quiet = {g: -1 for g in self.regions}
        self.hold = {g: -1 for g in self.regions}
        self.alarms: dict[str, list[int]] = {g: [] for g in self.regions}

    def step(self, r: int, rows: list[dict]) -> list[str]:
        fired = []
        for g in self.regions:
            e = float(sum(x["errors"] for x in rows if x["region"] == g))
            n = float(sum(x["n"] for x in rows if x["region"] == g))
            if n <= 0 or r <= self.hold[g]:
                continue
            s = self.st[g]
            s[0] += e
            s[1] += n
            p = s[0] / s[1]
            sd = np.sqrt(max(p * (1 - p), 1e-12) / s[1])
            if s[1] >= self.min_n and p + sd < s[2]:
                s[2], s[3], s[4] = p + sd, p, sd
            if r >= BURN_IN and r > self.quiet[g] and s[3] is not None and p + sd >= s[3] + self.lam * s[4]:
                fired.append(g)
                self.alarms[g].append(r)
                self.quiet[g] = r + QUIET
                self.st[g] = [0.0, 0.0, np.inf, None, None]
                if self.rebaseline != "at_alarm":
                    self.hold[g] = r + MITIGATION + getattr(self, "extra_hold", 0)   # + validation period
        return fired

    def external_start(self, r: int, g: str, hold_until: int) -> None:
        """Work 4 A1: a mitigation started by the policy (re-adaptation): the test restarts as after an alarm."""
        self.quiet[g] = max(self.quiet[g], r + QUIET)
        self.hold[g] = max(self.hold[g], hold_until)
        self.st[g] = [0.0, 0.0, np.inf, None, None]


class FlashServer:
    """Flash's server-side drift-aware adaptive optimizer (Panchal et al., ICML 2023, Algorithm 1, lines
    16-21), one instance per region. Delta = aggregated client model - current server model;
    m = b1 m + (1 - b1) Delta; v = b2 v + (1 - b2) Delta^2;
    b3 = v_prev^2 / ((Delta^2 - v)^2 + v_prev^2) (per coordinate); d = b3 d + (1 - b3)(Delta^2 - v);
    w = w + eta_g m / (sqrt(v) - d + tau). v starts at tau^2 as in FedAdam/FedYogi (Reddi et al., 2021);
    the denominator is floored at tau (guard; inactive when |Delta| << 1)."""

    def __init__(self, eta_g: float, beta1: float = 0.9, beta2: float = 0.99, tau: float = 1e-3):
        self.eta, self.b1, self.b2, self.tau = eta_g, beta1, beta2, tau
        self.m = self.v = self.d = None

    @torch.no_grad()
    def step(self, server: dict, averaged: dict) -> dict:
        keys = list(server)
        delta = {k: (averaged[k].double() - server[k].double()) for k in keys}
        if self.m is None:
            self.m = {k: torch.zeros_like(delta[k]) for k in keys}
            self.v = {k: torch.full_like(delta[k], self.tau ** 2) for k in keys}
            self.d = {k: torch.zeros_like(delta[k]) for k in keys}
        out = {}
        for k in keys:
            v_prev = self.v[k]
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * delta[k]
            self.v[k] = self.b2 * v_prev + (1 - self.b2) * delta[k] ** 2
            gap = delta[k] ** 2 - self.v[k]
            b3 = v_prev ** 2 / (gap ** 2 + v_prev ** 2 + 1e-30)
            self.d[k] = b3 * self.d[k] + (1 - b3) * gap
            denom = torch.clamp(self.v[k].sqrt() - self.d[k] + self.tau, min=self.tau)
            out[k] = (server[k].double() + self.eta * self.m[k] / denom).to(server[k].dtype).detach().clone()
        return out


def flash_local(model, states, xs, ys, batch, lr, epochs, gamma, logit_bias=None):
    """Flash's client side: up to `epochs` passes at `lr`, each vehicle stopping once the decrease of its
    loss falls below gamma / e (Algorithm 1, lines 6-13). Vehicles have no separate validation split, so the
    loss is the plain cross-entropy on the round's own examples."""
    from pilot.core import local_updates

    def ce(p, x, y):
        return torch.nn.functional.cross_entropy(functional_call(model, p, (x,)), y)
    loss_of = vmap(ce, in_dims=(0, 0, 0))
    current = list(states)
    with torch.no_grad():
        prev = loss_of(stack_states(current), xs, ys)
    active = torch.ones(len(states), dtype=torch.bool, device=xs.device)
    for e in range(1, epochs + 1):
        trained = local_updates(model, current, xs, ys, batch, lr, logit_bias=logit_bias)
        current = [t if bool(a) else c for t, c, a in zip(trained, current, active)]
        if e == epochs:
            break
        with torch.no_grad():
            now = loss_of(stack_states(current), xs, ys)
        active = active & ((prev - now) >= gamma / e)
        prev = now
        if not bool(active.any()):
            break
    return current


class Policy:
    def __init__(self, spec: dict | None, onset_round: dict[str, int] | None = None, regions=REGIONS):
        self.regions = tuple(regions)
        self.spec = spec or {}
        self.mode = self.spec.get("mode", "continuous")
        if self.mode not in ("continuous", "frozen", "triggered", "oracle", "always", "flash"):
            raise ValueError(f"unknown policy mode {self.mode}")
        self.flash = {}
        if self.mode == "flash":
            f = {k: self.spec[k] for k in ("eta_g", "beta1", "beta2", "tau") if k in self.spec}
            self.flash = {g: FlashServer(**f) for g in self.regions}
        # mitigation training (FedAlert's active-training phase): vehicles of a region in mitigation
        # train with this learning rate and this many passes over their round's examples
        self.mitigation_lr = self.spec.get("mitigation_lr")
        self.mitigation_epochs = int(self.spec.get("mitigation_epochs", 1))
        self.until = {g: -1 for g in self.regions}               # uploads allowed in rounds <= until
        self.episodes: dict[str, list[int]] = {g: [] for g in self.regions}
        self.detector = None
        if self.mode == "triggered":
            det = self.spec["detector"]
            if det == "D2":
                self.detector = OnlinePageHinkley(float(self.spec["tau"]), rebaseline="after_mitigation", regions=self.regions)
            elif det == "D8":
                self.detector = OnlineDDM(float(self.spec["tau"]), rebaseline="after_mitigation", regions=self.regions)
            else:
                self.detector = OnlineFedAlert(float(self.spec["tau"]), context=det == "D1c", rebaseline="after_mitigation",
                                               regions=self.regions, min_reporters=int(self.spec.get("min_reporters", 0)))
        self.onset_round = onset_round or {}
        self.oracle_done = {g: False for g in self.regions}
        # Validated retraining (the strengthened study's method): after a mitigation, `validate_rounds` rounds
        # without uploads in which the region's trained vehicles score the pre-mitigation and the new regional
        # model on their fresh batch (own current labels); the server keeps the new model only if its mean loss
        # is lower, otherwise it restores the pre-mitigation model.
        self.validate = int(self.spec.get("validate_rounds", 0))
        if self.validate and self.detector is not None:
            self.detector.extra_hold = self.validate
        self.new_starts: list[str] = []
        self.val = {g: [0.0, 0.0, 0] for g in self.regions}      # sum old loss, sum new loss, count
        self.decisions: dict[str, list] = {g: [] for g in self.regions}
        # backoff after a rollback: the region's detector stays quiet for QUIET x 2^k rounds after the k-th
        # consecutive rollback (reset when an adaptation is kept), so a region whose adaptations do not help
        # stops re-alarming on the same cause
        self.backoff_on = bool(self.spec.get("rollback_backoff", False))
        self.backoff = {g: 0 for g in self.regions}
        # Work 4 A1, adaptation after the alarm (docs/protocols/work4_a1.md). "fixed_rounds": length of every
        # mitigation (default MITIGATION; a longer fixed value is the ablation). "extend" ("adapt until
        # settled"): at the end of each chunk of MITIGATION rounds the mitigation is extended by one more chunk
        # while the region's population error rate (the published model's errors on the region's trained
        # vehicles' batches, already reported as pub_errors) fell by at least `delta` against the previous
        # chunk (the first chunk against the MITIGATION rounds before the start), up to `max_rounds`.
        # "readapt": after a kept adaptation, the error rate of the first MITIGATION rounds is the reference;
        # a later MITIGATION-round error rate at least `rise` above it starts a new mitigation.
        # Without these keys nothing below runs and earlier configurations are unchanged.
        self.fixed_rounds = int(self.spec.get("fixed_rounds", MITIGATION))
        ext, re_ = self.spec.get("extend") or {}, self.spec.get("readapt") or {}
        self.ext_delta = None if not ext else float(ext["delta"])
        self.ext_max = int(ext.get("max_rounds", MITIGATION)) if ext else MITIGATION
        # rule "chunk" (readiness round 1): chunk vs previous chunk, the first against the rounds before the start;
        # rule "trend" (round 2): the error rate of the chunk's last HALF rounds vs its first HALF rounds
        self.ext_rule = ext.get("rule", "chunk") if ext else "chunk"
        self.chunk_rounds: dict[str, list] = {g: [] for g in self.regions}
        self.rise = None if not re_ else float(re_["rise"])
        # "converge" (DareFL baseline, Drainakis et al., IFIP Networking 2024, convergence detection): every round
        # the region's KPI is the published model's accuracy on its trained vehicles' batches (pooled, 1 - error
        # rate); a mitigation goes on one round at a time until the KPI has not exceeded its best value of this
        # mitigation for `patience` rounds (DareFL's beta_4), up to `max_rounds`.
        conv = self.spec.get("converge") or {}
        self.conv_patience = None if not conv else int(conv["patience"])
        self.conv_max = int(conv.get("max_rounds", 720)) if conv else 720
        self.conv_best: dict[str, tuple | None] = {g: None for g in self.regions}
        self.conv_log: dict[str, list] = {g: [] for g in self.regions}
        self.a1 = (self.ext_delta is not None or self.rise is not None or self.fixed_rounds != MITIGATION
                   or self.conv_patience is not None)
        self.err_hist = {g: deque(maxlen=MITIGATION) for g in self.regions}     # per round [errors, n]
        self.chunk = {g: [0.0, 0] for g in self.regions}
        self.prev_rate: dict[str, float | None] = {g: None for g in self.regions}
        self.mit_start: dict[str, int | None] = {g: None for g in self.regions}
        self.after_keep: dict[str, dict | None] = {g: None for g in self.regions}
        self.chunk_log: dict[str, list] = {g: [] for g in self.regions}
        self.readapts: dict[str, list[int]] = {g: [] for g in self.regions}
        self._external: set[str] = set()

    def validating(self, r: int, region: str) -> bool:
        u = self.until[region]
        return self.validate > 0 and u >= 0 and u < r <= u + self.validate

    def record_validation(self, region: str, old_loss: float, new_loss: float) -> None:
        v = self.val[region]
        v[0] += old_loss
        v[1] += new_loss
        v[2] += 1

    def validation_ends(self, r: int) -> list[str]:
        return [g for g in self.regions if self.validate > 0 and self.until[g] >= 0 and r == self.until[g] + self.validate]

    def decide(self, r: int, region: str) -> bool:
        """True = keep the new model. Without any validation sample the new model is kept."""
        old, new, n = self.val[region]
        keep = n == 0 or new / n < old / n
        self.decisions[region].append({"round": r, "keep": keep, "n": n,
                                       "old_loss": old / n if n else None, "new_loss": new / n if n else None})
        self.val[region] = [0.0, 0.0, 0]
        if self.rise is not None:
            self.after_keep[region] = {"round": r, "ref": [0.0, 0], "rate": None} if keep else None
        if self.backoff_on and self.detector is not None:
            self.backoff[region] = 0 if keep else self.backoff[region] + 1
            if not keep:
                q = self.detector.quiet
                q[region] = max(q[region], r + QUIET * 2 ** self.backoff[region])
        return keep

    def allows_upload(self, r: int, region: str) -> bool:
        if self.mode in ("continuous", "always", "flash"):
            return True
        if self.mode == "frozen":
            return False
        return r <= self.until[region]

    def mitigating(self, r: int, region: str) -> bool:
        """Region trains in mitigation mode at round r ("always": every round)."""
        if self.mode in ("always", "flash"):
            return True
        return self.mode in ("triggered", "oracle") and r <= self.until[region]

    def end_of_round(self, r: int, rows: list[dict], trained_converted: dict[str, tuple[int, int]],
                     rsu_losses: dict[str, float] | None = None) -> None:
        """Decide mitigations that start at round r + 1 (listed in self.new_starts)."""
        starts = []
        if self.mode == "triggered":
            starts = self.detector.step(r, rsu_losses or {}) if isinstance(self.detector, OnlinePageHinkley) \
                else self.detector.step(r, rows)
            # an alarm during a validation period cannot start a new mitigation before the decision
            starts = [g for g in starts if not self.validating(r, g) and not self.validating(r + 1, g)]
        elif self.mode == "oracle":
            for g in self.regions:
                if self.oracle_done[g] or g not in self.onset_round:
                    continue
                n, conv = trained_converted.get(g, (0, 0))
                if r + 1 >= self.onset_round[g] or (r >= BURN_IN and n >= 5 and conv / n >= CONVERTED_SHARE):
                    starts.append(g)
                    self.oracle_done[g] = True
        if self.a1:
            starts = self._a1_round(r, rows, starts)
        self.new_starts = list(starts)
        for g in starts:
            self.episodes[g].append(r + 1)
            self.until[g] = r + self.fixed_rounds
            if self.a1:
                self._a1_start(r, g)

    # ---- work 4 A1 -------------------------------------------------------------------------------------------
    @staticmethod
    def _rate(acc) -> float | None:
        return acc[0] / acc[1] if acc[1] >= A1_MIN_ROWS else None

    def _hold_detector(self, r: int, g: str, external: bool = False) -> None:
        if self.detector is None:
            return
        hold_until = self.until[g] + self.validate
        if external and hasattr(self.detector, "external_start"):
            self.detector.external_start(r, g, hold_until)
        elif hasattr(self.detector, "hold"):
            self.detector.hold[g] = max(self.detector.hold[g], hold_until)

    def _a1_start(self, r: int, g: str) -> None:
        self.mit_start[g] = r + 1
        self.chunk[g] = [0.0, 0]
        self.chunk_rounds[g] = []
        hist = self.err_hist[g]
        self.prev_rate[g] = self._rate([sum(x[0] for x in hist), sum(x[1] for x in hist)])
        self.after_keep[g] = None
        if self.conv_patience is not None:              # one round at a time, until convergence
            self.until[g] = r + 1
            self.conv_best[g] = None
        self._hold_detector(r, g, external=g in self._external)

    def _a1_round(self, r: int, rows: list[dict], starts: list[str]) -> list[str]:
        acc = {g: [0.0, 0] for g in self.regions}
        for x in rows:
            if x["region"] in acc:
                acc[x["region"]][0] += float(x["errors"])
                acc[x["region"]][1] += int(x["n"])
        self._external = set()
        for g in self.regions:
            self.err_hist[g].append(acc[g])
            s = self.mit_start[g]
            if self.conv_patience is not None and s is not None and s <= r <= self.until[g]:
                kpi = 1 - acc[g][0] / acc[g][1] if acc[g][1] > 0 else None
                b = self.conv_best[g]
                if kpi is not None and (b is None or kpi > b[0]):
                    self.conv_best[g] = b = (kpi, r)
                if r == self.until[g]:
                    if r - (b[1] if b is not None else s) < self.conv_patience and r - s + 1 < self.conv_max:
                        self.until[g] = r + 1
                        self._hold_detector(r, g)
                    else:
                        self.conv_log[g].append({"start": s, "end": r, "best": None if b is None else list(b)})
            if self.ext_delta is not None and s is not None and s <= r <= self.until[g]:
                c = self.chunk[g]
                c[0] += acc[g][0]
                c[1] += acc[g][1]
                self.chunk_rounds[g].append(acc[g])
                if r == self.until[g] and (r - s + 1) % MITIGATION == 0:
                    if self.ext_rule == "trend":          # still falling within this chunk: first vs last HALF rounds
                        cr = self.chunk_rounds[g]
                        ref = self._rate([sum(x[0] for x in cr[:HALF]), sum(x[1] for x in cr[:HALF])])
                        rate = self._rate([sum(x[0] for x in cr[-HALF:]), sum(x[1] for x in cr[-HALF:])])
                    else:                                  # "chunk": this chunk against the previous one
                        rate, ref = self._rate(c), self.prev_rate[g]
                    extend = (rate is not None and ref is not None and ref - rate >= self.ext_delta
                              and r - s + 1 + MITIGATION <= self.ext_max)
                    self.chunk_log[g].append({"round": r, "ref": ref, "rate": rate, "extend": extend})
                    if extend:
                        self.until[g] += MITIGATION
                        self._hold_detector(r, g)
                    self.prev_rate[g], self.chunk[g] = self._rate(c), [0.0, 0]
                    self.chunk_rounds[g] = []
            k = self.after_keep[g]
            if self.rise is None or k is None or g in starts:
                continue
            if r - k["round"] <= MITIGATION:              # reference: the MITIGATION rounds after the decision
                if r > k["round"]:
                    k["ref"][0] += acc[g][0]
                    k["ref"][1] += acc[g][1]
                if r - k["round"] == MITIGATION:
                    k["rate"] = self._rate(k["ref"])
                    if k["rate"] is None:
                        self.after_keep[g] = None
                continue
            hist = self.err_hist[g]
            now = self._rate([sum(x[0] for x in hist), sum(x[1] for x in hist)])
            quiet = self.detector is not None and (r <= self.detector.quiet[g] or r <= getattr(self.detector, "hold", {}).get(g, -1))
            if (now is not None and now - k["rate"] >= self.rise and not quiet and self.until[g] < r
                    and not self.validating(r, g) and not self.validating(r + 1, g)):
                starts = starts + [g]
                self._external.add(g)
                self.readapts[g].append(r + 1)
        return starts

    def summary(self) -> dict:
        out = {"mode": self.mode, "spec": self.spec, "episodes": self.episodes, "mitigation_rounds": MITIGATION}
        if self.a1:
            out["a1"] = {"fixed_rounds": self.fixed_rounds, "chunks": self.chunk_log, "readapts": self.readapts,
                         "converge": self.conv_log}
        if self.validate:
            out["validation"] = self.decisions
        if self.detector is not None:
            out["alarms"] = self.detector.alarms
        return out


class P3Evaluator:
    def __init__(self, model, pools: dict[str, dict], region_domain: dict[str, str], concept, seed_key: int,
                 regions=REGIONS):
        self.regions = tuple(regions)
        default = self.regions == REGIONS
        self.code = (lambda g: g == "residential") if default else (lambda g: self.regions.index(g))
        self.model = model
        self.sets = {}
        for g in self.regions:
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
        for g in self.regions:
            x, y0 = self.sets[g]
            vehicles = [v for v, region in present.items() if region == g and v in personal]
            for k in range(0, len(vehicles), EVAL_CHUNK):
                chunk = vehicles[k:k + EVAL_CHUNK]
                preds = self._predict(stack_states([personal[v] for v in chunk]), x)
                for v, pred in zip(chunk, preds):
                    conv = v in self.concept.converted
                    y = self.concept.remap(y0) if conv else y0
                    macro, acc = self._macro(pred, y)
                    for key, val in (("round", r), ("vehicle", index[v]), ("region", self.code(g)),
                                     ("converted", conv), ("macro", macro), ("accuracy", acc)):
                        self.rows[key].append(val)
            pred = functional_call(self.model, published[g][1], (x,)).argmax(1)
            y = self.concept.remap(y0) if self.concept.active(g, t) else y0
            macro, acc = self._macro(pred, y)
            for key, val in (("round", r), ("region", self.code(g)), ("version", published[g][0]),
                             ("macro", macro), ("accuracy", acc)):
                self.server_rows[key].append(val)

    def save(self, out_dir) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "vehicle_eval.npz", **{k: np.asarray(v) for k, v in self.rows.items()})
        np.savez_compressed(out_dir / "server_eval.npz", **{k: np.asarray(v) for k, v in self.server_rows.items()})
