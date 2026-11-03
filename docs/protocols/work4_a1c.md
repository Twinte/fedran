# Work 4 A1 confirmation — adapting for as long as the drift spreads

Status: **FROZEN 2026-11-03** after readiness round 3 set DareFL's patience β₄ = 10 by the rule below. Author 2026-11-03: "Do the freeze trend and include the DareFL baseline". Committed and pushed before any confirmation run. Test pools, new training seeds.

## Question
Readiness on validation pools (rounds 1–2; `STATUS_work4.md`) produced a mechanism, **CARAVAN-A**: CARAVAN plus the trend duration rule plus re-adaptation. On 8 district blocks it recovered 92 % of Flash's S2 advantage at 6.6 % of Flash's uploads, with no cost without drift.

Rules and thresholds were chosen on those same blocks. This confirmation asks, on data not used before:
1. Does CARAVAN-A close at least half of the S2 gap between CARAVAN and Flash?
2. Is it safe without drift?
3. Is it cheap?
4. Does it beat a faithful DareFL (DDM detection plus convergence-stopped retraining), the closest prior mechanism?

## Setup
- **As P4:** VEDRA shared initialization, parked cars switched off, nominal links, α = 1, detection logging on.
- **Pools:** test pools for the evaluation of vehicles (`--eval-split test`).
- **Blocks (18):** same layouts and traffic as P4, with **training seeds never used in work 3 or 4**.

  | Layout | Assignments | Traffic | Training seeds | Blocks |
  |---|---|---|---|---|
  | Districts (K = 4) | dA, dB | 42, 43, 44 | 3, 4 | 12 |
  | Road class | B2a = cDay_rNight, B2b = cNight_rDay | 44 | 4, 5, 6 | 6 |

  - Warm models for the new seeds are built before the runs (`--prepare-warm`), into `artifacts/work4/a1c/warm` (never into VEDRA's shared folder).
- **Real drift:** none; S1 pedestrian ↔ truck; **S2 traffic light ↔ traffic sign (primary)**. Onsets as in P4: districts D3 08:00 → D0 08:30; road city 08:00, residential 08:20.

## Policies (10)
All triggered policies use the same adaptation step as P4: lr 0.03 × 5 passes during mitigation.

| Name | Detector | Duration and safety | Role |
|---|---|---|---|
| `a1c_frozen` | — | never adapt | reference |
| `a1c_flash` | — | Flash, continuous (η_g 0.003) | continuous reference |
| `a1c_caravan` | D1c (≥ 5 reporters, τ 0.42) | 15 rounds + 6-round validation + rollback backoff | CARAVAN as P4 |
| **`a1c_caravan_a`** | D1c, as CARAVAN | **trend rule (δ 0.01, max 120) + re-adaptation (rise 0.03)** + validation + backoff | **proposed** |
| `a1c_trend` | D1c | trend rule, no re-adaptation | ablation: value of re-adaptation |
| `a1c_fixed60` | D1c | fixed 60 rounds + validation + backoff | fixed-length frontier |
| `a1c_fixed120` | D1c | fixed 120 rounds + validation + backoff | fixed-length frontier |
| `a1c_darefl` | DDM (λ 2.5 districts, 2.0 road; P4) | **convergence detection, patience β₄**; no validation | **faithful DareFL** |
| `a1c_ddm_a` | DDM, as DareFL | CARAVAN-A's package (trend + re-adaptation + validation + backoff) | 2 × 2 attribution |
| `a1c_d1c_conv` | D1c, as CARAVAN | DareFL's convergence detection, patience β₄; no validation | 2 × 2 attribution |

- **Trend rule** (`extend.rule = trend`): at the end of each 15-round chunk, the mitigation gets another chunk if the region's population error rate in the chunk's last 7 rounds is at least δ below that of its first 7 rounds. The population error rate is the published model's errors on the region's trained vehicles' batches, already reported as `pub_errors`.
- **Re-adaptation:** after a kept adaptation, the error rate of the next 15 rounds is the reference. A later 15-round rate at least 0.03 above it starts a new mitigation.
- **DareFL's convergence detection** (Drainakis et al., IFIP Networking 2024): the mitigation goes on one round at a time until the region's KPI (1 − the same error rate, per round) has not exceeded its best value of the episode for β₄ rounds. DareFL tunes β₄ in its warm-up; here it is tuned on validation pools (round 3).
- **β₄ = 10** (set by readiness round 3 with the rule below). Rule (declared before the round-3 runs): of {5, 10, 20}, the patience with the best mean accuracy over S2 and no change, weighted equally, on the 8 readiness district blocks; ties go to the smaller value. The same β₄ is used for `a1c_d1c_conv` and for road class.

## Outcome (as P4)
- **Primary:** whole-run vehicle accuracy: supported-class macro under each vehicle's current rule, on a 512-crop fixed subset of the region's test pool, every 6 rounds, averaged over 07:30–09:00.
- **Secondary:** completed uploads, episodes, extensions, re-adaptations, rollbacks, and accuracy per region (descriptive).

## Analysis (`vehicular/work4_a1c_analysis.py`, committed before the runs; run once)
- Contrasts are paired by block: mean and 95 % t interval. Primary set: all 18 blocks pooled; per-layout results are descriptive.
- **Criteria:**

  | ID | Criterion | Condition |
  |---|---|---|
  | C1 safe | CARAVAN-A − CARAVAN, no change | CI lower bound > −0.5 pp |
  | C2 closes half the gap | per block (CARAVAN-A − CARAVAN) − ½ (Flash − CARAVAN), S2 | CI lower bound > 0 |
  | C3 cheap | uploads(CARAVAN-A) / uploads(Flash), S2 | ≤ 0.10 |
  | C4 beyond DareFL | CARAVAN-A − DareFL on the mean of S2 and no change per block | CI lower bound > 0 |

- **Verdict:**

  | Criteria met | Verdict |
  |---|---|
  | C1, C2, C3, C4 | **CONFIRMED, BEYOND DAREFL** |
  | C1, C2, C3; not C4 | **CONFIRMED, NOT BEYOND DAREFL** |
  | C2; not C1 | **CLOSES THE GAP, NOT SAFE** |
  | not C2 | **DOES NOT CLOSE HALF THE GAP** |

  Any other combination is reported as its list of criteria.
- **Reported descriptively:**
  - S1, and every policy against CARAVAN and Flash at each level;
  - share of the gap closed;
  - value of re-adaptation (CARAVAN-A − trend);
  - 2 × 2 attribution: detector effect within each duration package, and package effect within each detector;
  - the fixed-length frontier (accuracy vs uploads);
  - per region, per layout;
  - episodes, extensions, re-adaptations, rollbacks.

## Runs
- Per block: 10 policies × 3 levels = 30 runs. 18 blocks → **540 runs**.
- 6 + 6 in parallel on GPUs 0 and 1 (author 2026-10-21: use all GPUs available). About 15 min per run → about 11–12 h.
- The launcher skips finished runs and writes `scratch/logs/a1c.log`. The analysis runs automatically at the end → `artifacts/work4/a1c/a1c_analysis.json`.

## Readiness behind this protocol (exploratory, validation pools)
- **Round 1** (`a1_ready.json`):
  - identity of the A1 code with CARAVAN;
  - the "chunk" stopping rule was flawed: its reference predates the conversion when CARAVAN alarms at the onset.
- **Round 2** (`a1r2_ready.json`; 8 district blocks): CARAVAN-A +1.60 pp [0.74, 2.45] at S2 (92 % of the gap), −0.02 without change, 6.6 % of Flash's uploads.
  - fixed60 +1.58;
  - fixed120 +2.42 but −0.54 without change;
  - trend alone +1.31.
- **Round 3** (`a1r3`): DareFL's β₄ ∈ {5, 10, 20}.

## Limits
- One city; synthetic label swaps; crop classification.
- One adaptation step for all triggered policies.
- DareFL is re-implemented: no public code; regression KPI replaced by classification accuracy; our adaptation step instead of plain FL retraining.
- Road-class readiness was uninformative (Flash only +0.19 there), so road is tested for the first time here.
- The same traffic seeds as P4; only the training seeds are new.
