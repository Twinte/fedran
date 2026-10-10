# VEDRA corrected campaign — parked cars switched off (frozen plan)

Status: **FROZEN 2026-10-10, approved by the author ("pode seguir e rodar")**. This file, the configs and the analysis code are committed **and pushed before any run**. Earlier results (`main_freeze.md`, `ext_weather_freeze.md`, `replication_shared_init.md`, mitigation POC) are not changed. This is a new, separate confirmatory campaign. It lives in the VEDRA checkout `~/ResearchFL/fedran`; outputs go to `artifacts/vehicular/main_most*_corrected/`.

## Why

The work-3 parking check (`fedran_work3/docs/protocols/work3_parkcheck.md`; result in `fedran_work3/docs/STATUS_work3.md`) found that:
- **85 %** of cohort vehicle-seconds in the 07:00–09:00 window are parked (stopped ≥ 10 min); 666 of the 1,000 cohort cars park.
- VEDRA's observation schedule gave every present vehicle new road images regardless of speed. Parked cars therefore observed, trained, uploaded and used RSU capacity; regional models were trained mostly by parked cars.
- **Switching parked cars off changed three of four pre-declared measures materially** (validation pools, traffic 42, seeds 1–2):

  | Measure | As run | Parked off |
  |---|---|---|
  | Severity over the MMD span | 7.7 pp | 4.2 pp (still significant) |
  | Day–night forgetting at 60 s | 5.5 pp | 1.5 pp |
  | Share of the arrival drop closed by 30 s | 89 % | 61 % |
  | Collaboration benefit | 2.6 pp | 3.7 pp |
  | Upload completion | 50 % | 94 % |

That check was a screening. This campaign gives the publishable numbers.

## The only change

New configs `configs/vehicular/main_most{,_traffic43,_traffic44}_corrected.json`, each equal to the corresponding `*_shared.json` (the frozen replication setup) plus:

- **`main.parked_inactive = {min_stop_s: 60, speed_mps: 0.1, intervals: …}`.**
  - **Parked** = a run of consecutive trace seconds with speed < 0.1 m/s lasting ≥ 60 s. The whole run counts, including its first minute: the car is switched off when it parks.
  - **Switched off** = no observations, no local training, no uploads or downloads while parked. The personal model is kept and resumes when the car drives again.
  - Intervals come from each traffic seed's own traces (`vehicular/parking.py`).
- **`output_dir` → `artifacts/vehicular/main_most{…}_corrected`**, whose `inputs/`, `warm/` and `bdd/` link to the frozen replication's. The traces, regions, cohort, RSUs, V2I contacts, pools and shared-initialization warm models are therefore identical.

Everything else is identical to `replication_shared_init.md`: warm-up, local learning, radio, rounds, seeds and metric.

**Code:** VEDRA `main` fast-forwarded to branch `work3`. All work-3 keys are off by default, and identity checks passed: a config without `parked_inactive` reproduces the replication bit for bit.

## Runs

- **Primary:** 9 assignments × traffic seeds 42/43/44 × training seeds 1/2/3 × {`full_nominal`, `unchanged_full_nominal`, `local`} = **243 runs**, test pools.
- **Sensitivity** (parking threshold): `min_stop_s = 300` instead of 60, traffic 42, training seeds 1–3, {`full_nominal`, `unchanged_full_nominal`} = **54 runs**, test pools.
- **Order:** primary first, then sensitivity.
- **Execution:** GPU 1 only (GPU 0 belongs to a colleague), 4 in parallel, nice 19. A failed run is re-run deterministically from scratch.
- **Expected cost:** parked-off runs train about 7× fewer vehicle-rounds. Roughly 4–6 h for the primary and about 1.5 h for the sensitivity.

## Analysis (`vehicular/corrected_analysis.py`, run once on the complete campaign)

**Primary** — identical to `replication_shared_init.md`:
- **Block value:** the arrival gap (supported-class macro, 60 s horizon) of `full_nominal` minus `unchanged_full_nominal`.
- **Regression:** OLS of the 9 assignment means on ResNet-18 MMD and difficulty. The metadata are those of `main_analysis.json`, not recomputed. t-test of β1 with 6 df.
- **Decision:**
  - **supported** if β1 > 0 and p < 0.05;
  - **not supported** if the upper 95 % bound of the effect over the MMD span is below 1.5 pp;
  - **inconclusive** otherwise.

**Secondary** (declared; no multiplicity claims):
1. The same model for `local` vehicles.
2. Absolute collaboration benefit: `full_nominal` − `local` before the crossing, on arrival and at 30/60/120 s. Reported with a 95 % CI over assignments and the count of positive assignments.
3. The primary without difficulty, the Spearman correlation and per-direction fits.
4. Change of each assignment's primary value vs the shared-initialization replication (descriptive).
5. Sensitivity: the primary fitted on traffic 42 with `min_stop_s = 300`, side by side with the 60 s fit on traffic 42.
6. **Impact characterization recomputed** (`impact_analysis.py` logic):
   - per-crossing arrival-gap distribution (share > 10 / 20 pp), recovery while still in the destination, forgetting, first entries vs returns, per-class gaps;
   - exposure: the share of time within 120 s after a crossing, and the degraded share. **The denominator is non-parked (driving) cohort time**, with the old all-time denominator reported alongside for comparison.
7. Process counts: trained and parked vehicle-rounds, upload and download completion.

## Reading rules (declared now)

- **If the primary is supported:** the paper reports the severity relation with the **corrected effect size as the headline**. Every magnitude statement in the draft is replaced by this campaign's values: the ~8 pp day–night cost, "44 % > 10 pp", forgetting, recovery, exposure, collaboration benefit and "collaboration amplifies severity". The parked-car correction is described in the methods, together with the sensitivity result.
- **If it is not supported or inconclusive:** the paper reports that. The claim rests on what remains (local vehicles, the warm-model analyses), stated as such.
- **Results not repeated here** (weather extension, direction probe, mitigation POC, headroom) were produced with parked cars learning. The paper either labels them as such or they are re-run under a separate protocol (author's decision, after this campaign).
- No setting is changed after any outcome of this campaign is seen.

## Before freezing (checklist)
1. Parked intervals for traffic 43 and 44 built; report parked shares.
2. Identity check: `*_corrected` without `parked_inactive` reproduces `*_shared` (60 rounds, one block).
3. Smoke run of one corrected block (60 rounds) per traffic seed.
4. `corrected_analysis.py` tested on synthetic blocks.
5. Commit + push; then launch.

## Pre-freeze checks (done 2026-10-10, before any test-pool run)
- **Parked share of cohort trace-seconds** (60 s rule): traffic 42 / 43 / 44 = 85.4 / 85.6 / 85.6 %, with 666 / 665 / 658 cars parking. The 300 s rule (traffic 42): 85.3 %, 632 cars.
- **Identity:** `main_most_corrected` without `parked_inactive` reproduces `main_most_shared` exactly (60 rounds, cNight_rDay seed 2, validation pools: transitions, server hashes, logs).
- **Smoke run** (60 rounds, cDay_rNight seed 1, validation pools), per traffic seed: about 4,000 trained vs 16,800 parked vehicle-rounds; upload completion 0.94.
- **Tests:** full suite passes, including `tests/test_vehicular_corrected_analysis.py`.
