# Work 3 P3 — does adapting only on context-aware alarms pay?

Status: **FROZEN 2026-10-12 (author: "freeze and launch it as written"), committed and pushed before any P3 run.** Test pools. Author chose P3 after P1/P2-bis (2026-10-12: "go with option 2").

## Question
H3 of the plan (`work3_drift_discrimination_plan.md`): under realistic mobility, with both location drift and a real concept change, does triggering adaptation only on the context-aware detector D1c beat:
- never adapting;
- adapting on every alarm of FedAlert (D1);

in accuracy and in communication?

P1/P2-bis (gate PARTIAL) showed:
- D1c raises no more false alarms between day and night regions than in the control, while FedAlert raises ×12 more;
- D1c catches real changes where they start, but not reliably where they arrive through vehicles.

P3 measures what that is worth when alarms act.

## Setup
- **Configuration:** VEDRA shared initialization, parked cars switched off, nominal links, α = 1, detection logging on (the online detectors read the logged signals).
- **Pools:** test pools for training-time evaluation. RSU sets as in P1/P2 (validation pools; not used here).
- **Backgrounds:** day–night, both directions.
  - B2a = cDay_rNight;
  - B2b = cNight_rDay.
- **Concept change** (as P1/P2-bis; onset 08:00 city street, 08:20 residential):

  | Level | Swap | Role |
  |---|---|---|
  | none | — | false-adaptation test |
  | S1 | pedestrian ↔ truck | secondary |
  | S2 | traffic light ↔ traffic sign | **primary** |

- **Replicates:** traffic 42 with training seeds 1, 2, 3, and traffic 43 with seeds 1, 2, 3. Earlier studies used these seeds only on validation pools.

## Policies (`vehicular/adaptation.py`; the policy is a configuration key)

| Configuration | Policy |
|---|---|
| `p3_frozen` | never adapt: no uploads; regional models stay as after warm-up |
| `p3_continuous` | VEDRA's standard training (every round, 1 local step at lr 0.001); reference |
| `p3_always` | every round a mitigation round: strong training and uploads; upper reference |
| `p3_trig_D1` | FedAlert's protocol with FedAlert's detector (D1), threshold 0.52 |
| `p3_trig_D1c` | FedAlert's protocol with the context-aware detector (D1c), threshold 0.68 |
| `p3_trig_D2` | FedAlert's protocol with the server-side detector (D2: Page-Hinkley on the published model's loss on the region's labelled RSU set), λ 0.001 |
| `p3_oracle` | one mitigation per region at the true target round (onset, or ≥ 10 % converted) |
| `p3_flash` | detection-free baseline: Flash (Panchal et al., ICML 2023). Every vehicle uploads every round; client early stopping (up to 5 passes at lr 0.03, stopping when the loss decrease falls below γ / e, γ = 0.04, on the round's own examples); each regional server applies Flash's drift-aware adaptive step (β1 0.9, β2 0.99, τ 10⁻³, v₀ = τ², η_g **0.003**) |

**FedAlert's protocol:**
- Regional models stay fixed (monitoring) until the region alarms.
- Then **15 mitigation rounds** follow, in which the region's vehicles train strongly and upload, and the server aggregates.
- Then the region's baselines are rebuilt (RECAL 5 rounds). No alarms during mitigation plus 10 cooldown rounds.

**Mitigation training:** learning rate **0.03** and **5 passes** over the round's examples (VEDRA: 0.001, 1 pass). Downloads and incorporation are VEDRA's under every policy.

**Online detectors** replay the offline D1 / D1c exactly when no mitigation intervenes (tests: 9 cases). The thresholds were calibrated in monitoring mode on readiness runs: frozen servers, no change, validation pools, traffic 42 seeds 1–3, ≤ 0.5 false alarms per region-hour on B0.

| Detector | Threshold | Inflation (B2 vs B0) |
|---|---|---|
| D1 | 0.52 | ×23 |
| D1c | 0.68 | ×1.6 |
| D2 | λ 0.001 | none: with frozen servers the RSU loss is constant (SD 0) until the RSU relabels its set at the region's onset |

**D2 assumption (stated in the paper):** it needs labelled data at the RSU that follow the current rule. With frozen servers its signal is noise-free, so D2 behaves as an onset oracle for its region: it fired exactly at 08:00 and 08:20 on the S2 readiness run and never without change. It shows what labelled infrastructure buys, not what vehicle-side detection achieves.

**Runs:** 276 in total.
- No change: 7 policies × 2 backgrounds × 6 replicates (the oracle has no target without a change).
- S1 and S2: 8 policies × 2 backgrounds × 6 replicates each.

## Outcome
- **Primary:** whole-run accuracy, i.e. the supported-class macro accuracy (pedestrian, car, truck, traffic light, traffic sign) of every present vehicle's personal model.
  - Scored on a fixed 512-crop subset of its region's test pool, labelled by the vehicle's **own current rule** (converted vehicles: swapped labels).
  - Scored every 6 rounds and averaged over 07:30–09:00.
- **Secondary:**
  - accuracy after the city onset;
  - published regional models on the same subsets under the region's rule;
  - completed uploads (communication spent on adaptation);
  - mitigation episodes.

## Analysis (`vehicular/p3_analysis.py`, run once)
- **Contrasts:** paired by block (background × replicate, n = 12), with the mean difference and a 95 % t interval.
- **Criteria:**

  | Criterion | Condition |
  |---|---|
  | pays_S2 | D1c-triggered − frozen > 0 at S2 (CI above 0) |
  | cheaper_S2 | uploads(D1c-triggered) ≤ 0.5 × uploads(D1-triggered) at S2 |
  | non_inferior_S2 | D1c-triggered − D1-triggered > −0.5 pp at S2 (CI lower bound) |
  | safe_nochange | D1c-triggered − frozen > −0.5 pp without change (CI lower bound) |

- **Verdict:**

  | Criteria met | Verdict |
  |---|---|
  | all four | **SELECTIVE ADAPTATION PAYS** |
  | pays, safe and cheaper; not non-inferior | **CHEAPER BUT WORSE** |
  | pays and safe; not cheaper | **NOT CHEAPER** |
  | pays; not safe | **ADAPTS, BUT FALSE ADAPTATION COSTS** |
  | not pays | **NO BENEFIT** |

- **Reported descriptively:**
  - D2-triggered and Flash against D1c-triggered and frozen (accuracy, uploads), at every level;
  - S1;
  - D2-triggered and Flash against D1c-triggered and frozen (accuracy, uploads), at every level;
  - always, continuous and oracle as references;
  - per-direction (B2a / B2b) and per-traffic-seed breakdowns.

## Readiness (exploratory, validation pools, traffic 42 seed 1, before freezing)
**Mechanics (first readiness, weak mitigation = VEDRA training):**
- episodes, gating and uploads behave as designed;
- with policy "continuous", VEDRA is reproduced bit for bit, both before and after adding mitigation training.

**Under S2 no policy recovered** (accuracy after the onset):

| Policy | Accuracy after onset |
|---|---|
| frozen | 45.6 % |
| continuous | 47.1 % |
| oracle | 47.1 % |
| no change (reference) | 80.3 % |

VEDRA's per-round training cannot relearn a swap in 90 min. Hence mitigation training.

**Mitigation-strength grid (complete):**

| Setting | Oracle after S2 onset | Always after S2 onset | Always, no change (frozen 80.4 %) |
|---|---|---|---|
| lr 0.01 × 3 passes | 51.0 % | 59.1 % | 74.7 % |
| lr 0.03 × 5 passes | 55.8 % | 62.3 % | 72.9 % |

**Adopted:** lr 0.03 × 5, the setting where the oracle recovers most. The choice did not use any D1 or D1c outcome.

**Without change, weak mitigation** (single seed, descriptive):

| Policy | Accuracy | Uploads | Episodes |
|---|---|---|---|
| D1-triggered | 79.3 % | 4,208 | 18 |
| D1c-triggered | 79.7 % | 478 | 2 |
| frozen | 80.4 % | 0 | — |

**Flash and D2 (added at the author's request, 2026-10-12), readiness:**
- Tests: online D2 equals offline D2; FlashServer equals Algorithm 1; client early stopping correct at both limits.
- No public code or appendix values for β1, β2, τ: FedAdam / FedYogi defaults (Reddi et al., 2021) are used.
- Server learning-rate grid (validation pools, traffic 42 seed 1). Rule declared before the runs: the best mean whole-run accuracy over no change and S2.

  | η_g | 0.001 | 0.003 | 0.01 | 0.03 |
  |---|---|---|---|---|
  | Mean whole-run accuracy | 68.8 | **69.0** | 68.6 | 68.0 |

  Flash behaves like `always`: S2 whole-run 65.9 %, no change 72.0 % (frozen 80.4 %).
- D2-triggered (single seed): S2 whole-run 63.7 % with 949 uploads; no change 80.4 % with 0 uploads.

## Limits
- One city, two traffic seeds, day–night backgrounds only.
- Synthetic label swaps.
- One adaptation action (strong local training plus FedAvg for 15 rounds), not tuned per policy.
- Thresholds calibrated on validation-pool readiness runs.
- The oracle gets one episode per region; triggered policies can re-alarm.
