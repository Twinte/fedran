# Work 3 P4 — validated adaptation across regions (confirmation for the paper)

Status: **FROZEN 2026-10-13 (author: "Freeze and launch", after the readiness re-check), committed and pushed before any P4 run.** Test pools.

## Question
P3 (`work3_p3.md`, verdict ADAPTS, BUT FALSE ADAPTATION COSTS) showed that adapting on the alarms of the context-aware detector D1c recovers about 10 pp after a real drift with about 3 % of Flash's uploads, but costs 1.05 pp when nothing changes, all of it in the data-poor residential region.

P4 asks whether the full mechanism of the paper (CARAVAN = D1c alarms + validated adaptation) removes that cost while keeping the gain, and whether this holds:
- with more regions and a graded range of regional data volume (districts);
- on a traffic seed not used before (two-region replication on traffic 44);
- against DDM, the detector DareFL uses to trigger retraining in vehicular FL.

## Setup
- **Configuration:** VEDRA shared initialization, parked cars switched off, nominal links, α = 1, detection logging on.
- **Pools:** test pools for the evaluation of vehicles. RSU sets (D2) as in P3.
- **Layouts and replicates:**

  | Layout | Assignments | Traffic seeds | Training seeds | Blocks per level |
  |---|---|---|---|---|
  | Districts (K = 4, `strips.json`) | dA, dB | 42, 43, 44 | 1, 2 | 12 |
  | Road class (replication) | B2a = cDay_rNight, B2b = cNight_rDay | 44 | 1, 2, 3 | 6 |

  - Districts: dA = {D0 city_night, D1 res_day, D2 res_night, D3 city_day}; dB = {D0 res_day, D1 city_night, D2 city_day, D3 res_night} (`configs/work3/districts_t4*.json`, commit eb6c0cc).
  - Traffic 44 was never used in work 3 learning runs; traffic 42 and 43 with these training seeds were used only on validation pools (readiness), except road-class traffic 42/43 in P3 (not reused here).
- **Real drift** (as P3): none; S1 pedestrian ↔ truck; **S2 traffic light ↔ traffic sign (primary)**.
  - Districts: onsets D3 08:00, D2 08:10, D1 08:20, D0 08:30.
  - Road class: city street 08:00, residential 08:20.

## Policies

| Configuration | Policy |
|---|---|
| `p4_frozen` | never adapt |
| `p4_flash` | Flash, as P3 (η_g 0.003) |
| `p4_trig_D1` | FedAlert's protocol, D1 (FedAlert as published) |
| `p4_trig_D1c` | CARAVAN without validation: D1c with at least 5 reporting vehicles |
| `p4_trig_D1c_val` | **CARAVAN**: as `p4_trig_D1c`, plus validated adaptation (W = 6 rounds) and rollback backoff |
| `p4_trig_D1_val` | ablation: D1 with validated adaptation and backoff |
| `p4_trig_D2` | server-side validation monitoring (Page-Hinkley on the RSU set), as P3 |
| `p4_trig_D8` | DDM (Gama et al. 2004) on the published model's errors on the vehicles' batches (DareFL's detector) |
| `p4_oracle` | one adaptation per region at the true target round, as P3 (no-change level excluded) |

Continuous and always are not repeated (P3 references).

- **Adaptation step** (all triggered policies, oracle): as P3, 15 rounds, lr 0.03 × 5 passes.
- **Validated adaptation:** after the 15 adaptation rounds, 6 rounds without uploads in which the region's training vehicles score the pre-adaptation and the adapted regional model on their fresh batch (own current labels); the adapted model is kept only if its mean loss is lower, else the pre-adaptation model is restored. **Backoff:** after the k-th consecutive rollback of a region its detector stays quiet for 25 × 2^k rounds; reset when an adaptation is kept. (commit 89fc2aa; 28 tests pass)
- **Minimum reporters (D1c only):** the critical-mass rule needs at least 5 synced reporting vehicles in the round. Readiness showed that without it D1c cannot reach the false-alarm budget in small districts (8 vehicles per round in D0), since one or two reporters make the alert rate 0 or 1. D1 stays as published.

## Thresholds (monitoring mode, validation pools, ≤ 0.5 false alarms per region-hour on the control)

| Detector | Districts (control: unchanged data, dA/dB, t42 seeds 1–2) | Road class, traffic 44 |
|---|---|---|
| D1 | 0.52 (inflation ×9.7 / ×12.1) | 0.52 (P3, frozen) |
| D1c, ≥ 5 reporters | 0.42 (×1.3 / ×1.6) | 0.42 (t42 seeds 1–2: B2a ×3.5 on 6 vs 1 alarms, B2b ×0.5) |
| D2 | λ 0.001 (no false alarms) | λ 0.001 (P3) |
| D8 | λ 2.5 (×1.2 / ×0.8) | λ 2.0 (B2a ×2.7, B2b ×1.7) |

- Road class keeps P3's frozen thresholds for D1 and D2 (replication) and uses the readiness values for the two detectors that P3 did not have.
- D1c 0.42 used in the ready5 re-check (alarm counts on districts and road class are small; to approve with the protocol).

## Outcome (as P3)
- **Primary:** whole-run vehicle accuracy (supported-class macro, own current rule, 512-crop fixed subset of the region's test pool, every 6 rounds, averaged over 07:30–09:00).
- **Secondary:** completed uploads; adaptation episodes; rollbacks; accuracy per region (descriptive).

## Analysis (`vehicular/p4_analysis.py`, to be written and committed before the runs; run once)
- Contrasts paired by block, mean difference and 95 % t interval.
- **Primary set:** all 18 blocks (12 districts + 6 road class) pooled. Per-layout results are reported, descriptive.
- **Criteria:**

  | ID | Criterion | Condition |
  |---|---|---|
  | C1 safe | CARAVAN − frozen, no change | CI lower bound > −0.5 pp |
  | C2 pays | CARAVAN − frozen, S2 | CI lower bound > 0 |
  | C3 validation helps | CARAVAN − CARAVAN w/o validation, no change | CI lower bound > 0 |
  | C4 non-inferior to DDM | CARAVAN − DDM-triggered, S2 | CI lower bound > −0.5 pp |
  | C5 cheap | uploads(CARAVAN) / uploads(Flash), S2 | ≤ 0.10 |

- **Verdict:**

  | Criteria met | Verdict |
  |---|---|
  | all five | **CARAVAN CONFIRMED** |
  | C1, C2, C3, C5; not C4 | **CONFIRMED, NOT BETTER THAN DDM** |
  | C2 and C3; not C1 | **VALIDATION HELPS, COST REMAINS** |
  | C2; not C3 | **VALIDATION DOES NOT HELP** |
  | not C2 | **NO BENEFIT** |

  (Hierarchy approved with the protocol; any other combination is reported as its list of criteria.)
- **Reported descriptively:** S1; every policy against frozen and Flash; the ablation D1 + validation (does validation also rescue a non-context detector?); D2 and oracle; per-district gain against the district's training vehicles per round (dose–response of the false-adaptation cost); rollbacks per episode and whether rollbacks happened after real drift.

## Runs
- Per block: 8 policies without change + 9 with S1 + 9 with S2 = 26.
- Districts 12 blocks × 26 = 312; road class 6 × 26 = 156; **468 runs**, 10 in parallel on GPU 1, about 25 min each → about 20 h.
- Launcher writes `scratch/logs/p4.log`; the analysis runs automatically at the end → `artifacts/work3/p4/p4_analysis.json`.

## Readiness (exploratory, validation pools, before freezing)
**ready4** (traffic 42, seeds 1–2; 22 runs, all ok):
- FedAlert's inflation replicates on districts (×9.7 / ×12.1); D1c without minimum reporters could not reach the budget (0.58 false alarms per region-hour at the maximum critical mass 1.0).
- Method smoke (dA, seed 1, D1c τ 0.68, validation without backoff):
  - no change: frozen 75.0; D1c 73.7 (2 episodes; D2 district −4.8 pp); D1c + validation 74.5, 7 episodes, **all 7 rolled back** (each rollback had lower old-model loss), but the region re-alarmed after every rollback (uploads 713 → 2,199);
  - S2: frozen 56.1; D1c 61.4; D1c + validation 60.0 (after the onsets, adapted models were kept in D0, D1, D3 and twice in D2); oracle 57.1 (one adaptation per region does not follow a drift that keeps arriving through vehicles).
- Fixes adopted (author approved 2026-10-13): minimum reporters for D1c; rollback backoff.

**ready5** (re-check of the fixes; districts dA/dB, t42 seeds 1–2, no change and S2; 20 runs, all ok; `helpers/x15_ready5.sh`). D1c with ≥ 5 reporters, τ 0.42; 4 blocks, so descriptive only:

| Level | D1c vs frozen | CARAVAN (D1c + validation + backoff) vs frozen | CARAVAN vs D1c | Uploads D1c / CARAVAN |
|---|---|---|---|---|
| No change | −0.66 pp (blocks −1.43, −0.93, −0.61, +0.33) | −0.32 pp (−0.95, +0.02, −0.36, +0.02) | +0.34 (3 of 4 blocks) | 728 / 1,014 |
| S2 | +7.91 pp | +7.60 pp | −0.31 | 1,764 / 1,489 |

- Without change, 14 of 17 validation decisions rolled back; the 3 kept adaptations include one in dA seed 1, D1, that lowered the CE loss but also lowered the outcome (supported-class macro accuracy, −3.9 pp in that district). The validation rule uses the CE loss over all classes while the outcome is a macro over five classes, so they can disagree.
- The backoff stopped the re-alarm loop (at most 8 episodes per run, against 7 in one district alone before).
- Under S2, 19 of 22 decisions kept the adapted model; the 3 rollbacks were before the onset or late. One early rollback (dB seed 1, D1, before the onset) plus backoff delayed the later adaptation there (−1.0 pp for that block).
- Remaining cost without change: the 21 rounds of adaptation and validation during which vehicles use the adapted model (published before validation), and kept adaptations that the loss favours but the outcome does not.
- **Expected P4 outcome from these numbers (not a decision rule):** C2, C3 and C5 likely; C1 borderline (a mean of −0.3 pp with 18 blocks gives a lower bound near −0.5); C4 unknown.

## Limits
- One city; synthetic label swaps; crop classification.
- One adaptation action, not tuned per policy.
- The oracle is a single onset-timed adaptation per region, not an upper bound when the drift keeps arriving through vehicles.
- D2 assumes labelled RSU data under the current rule.
- Thresholds from validation-pool readiness runs with few alarms.
