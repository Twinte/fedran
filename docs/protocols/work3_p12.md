# Work 3 P1/P2 — does mobility inflate drift detectors, and which detector still catches a real change?

Status: **DRAFT, to be frozen and committed before any P1/P2 run** (plan: `work3_drift_discrimination_plan.md`, §3–5). Exploratory but fixed in advance. Validation pools only.

## Setup
- **Config:** VEDRA shared-initialization config with **parked cars switched off** (parking check, `work3_parkcheck.md`), traffic seed 42, nominal links.
- **Logging:** detection logging on (`--log-detection`, key `main.detection`). Logging only reads states.
- **V2V contacts:** `artifacts/work3/v2v/contacts_v2v_traffic42_moving.parquet` (TR 37.885 urban, parked cars excluded).
- **Injected concept change** (runs marked "change"):
  - Labelling-rule update **truck → car** (class 3 → 2), onset **08:00 in city street** and **08:20 in residential**.
  - A vehicle converts permanently at its first active round in a region whose onset has passed. From then on it trains on remapped labels.
  - RSU validation sets are relabelled from their region's onset.
- **Backgrounds:**

  | ID | Assignment | Configuration | What it represents |
  |---|---|---|---|
  | B0 | cDay_rNight | `unchanged_full_nominal` | mobility, no region difference; calibration background |
  | B1 | cDay_rDay | `full_nominal` | similar regions |
  | B2a | cDay_rNight | `full_nominal` | day–night |
  | B2b | cNight_rDay | `full_nominal` | night–day; asymmetry |

- **Runs:** 4 backgrounds × {no change, change} × training seeds 1–3 = **24 runs**.
- **Identity check before the runs:** for a 60-round `cDay_rNight` seed-1 `full_nominal` run with parked cars off, logging on (no concept change) must give the same transitions and server hashes as logging off.

## Detectors (`vehicular/detectors.py`, open loop)
- **D1** FedAlert (native vehicle-side rules; server alert rate with divergence check).
- **D2** RSU Page-Hinkley on the published model's loss.
- **D3** update-norm variance.
- **D4** fleet-wide V2V pairwise IQR (Ch. 6).
- **D4r** the same within one region.
- **D5** location-conditioned V2V: same region and both last took in this region's model.
- **D6** FedDAA-style prototypes.
- **D7** input-statistics shift.
- Every alarm is followed by 25 quiet rounds. Burn-in is 07:00–07:30 (180 rounds), with no alarms during it.

## Calibration and measures (`vehicular/discrimination_analysis.py`, run once)
- **Calibration:** each detector's threshold is the smallest grid value giving ≤ **0.5 alarms per region-hour on B0 without change** (pooled over seeds). FedAlert is also reported at its published critical mass of 0.10.
- **False alarms:** alarms per region-hour on B1 / B2 without change. **Inflation** = (FA + ε) / (FA_B0 + ε), with ε = 1 / pooled B0 region-hours.
- **Detection:**
  - **Target** per region = the region's onset, or earlier, the first round in which ≥ 10 % of its active trained vehicles are converted.
  - **Detected** = an alarm in [target, target + 20 min].
  - **Reported:** detection rate over runs × regions, median delay, alarms before target.

## Gate G1 (B2 = mean of B2a and B2b, calibrated thresholds)
- **Problem exists:** at least one of D1–D3 has inflation ≥ 3.
- **Remedy exists:** D4 or D5 has inflation ≤ 1.5 and detection rate ≥ 0.80.
- **Outcomes:**
  - **GO** (problem and remedy): freeze P3 (utility, test pools).
  - **PROBLEM, NO REMEDY:** report that the V2V detector's specificity does not survive realistic mobility, and redesign before P3.
  - **NO PROBLEM:** location drift does not inflate standard detectors. Write a short negative section and pivot to RQ4 integration on static drift.

## Limits
- One traffic seed; 3 training seeds.
- Open-loop detectors (alarms do not trigger adaptation here).
- FedDAA prototypes are computed with the model published in each round, not one common model.
- The input-shift detector uses batch mean brightness, a crude stand-in for FL-HVD's KS tests on features.
