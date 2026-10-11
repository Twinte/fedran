# Work 3 P1/P2-bis — context-aware detectors and a graded concept change

Status: **FROZEN 2026-10-11, committed and pushed before any P1/P2-bis run.** Approved in direction by the author (2026-10-11: "go ahead with the redesign and the class check"). Validation pools only; test pools stay reserved for P3.

## Why

P1/P2 (`work3_p12.md`, gate G1) ended **PROBLEM, NO REMEDY**:
- location drift inflated false alarms of FedAlert ×12 and of the V2V statistics ×13–20 between day and night regions;
- no detector caught the truck→car change at matched false alarms.

Development work after G1 (exploratory, on the P1/P2 logs; `STATUS_work3.md`) found three causes of the inflation and one cause of the missed detections.

**Causes of inflation:**
1. FedAlert keeps one baseline per vehicle, built in the region where the vehicle started. Every crossing into a region with different data therefore looks like drift. Training loss is about 0.9 in night residential data and 0.35–0.6 elsewhere.
2. V2V statistics use a 3-round window. In the residential region, with 2–5 synced pairs per round, they are estimated from few pairs, and their noise depends on the region's traffic.
3. Statistics are standardised against 07:00–07:30, while the loss of the regional models is still rising after warm-up.

**Cause of the missed detections:** the truck→car change barely changes what a model gets wrong. On warm models it moves accuracy by −0.6 to +0.4 pp, because trucks are 1–4 % of the crops. It is far smaller than the location drift it was meant to stand out from (day–night arrival gap 4.2 pp, VEDRA final campaign).

Context-aware variants of FedAlert and the V2V statistics removed the inflation on the P1/P2 logs (inflation 1.5–2.1), but those logs only contain the negligible change. P1/P2-bis therefore:
- tests the variants on **fresh replicates**;
- uses **graded changes**, with their cost measured in the same units as location drift.

## Setup (unchanged from P1/P2 unless stated)
- **Configuration:** VEDRA shared initialization, **parked cars switched off**, nominal links, `full_nominal` / `unchanged_full_nominal`.
- **Logging:** `--log-detection`; logging only reads states (identity checked in P1/P2).
- **V2V contacts (moving vehicles only, TR 37.885 urban):**
  - traffic 42: `artifacts/work3/v2v/contacts_v2v_traffic42_moving.parquet`;
  - traffic 43: `artifacts/work3/v2v/contacts_v2v_traffic43_moving.parquet` (34 contacts per round, LOS 20 % / NLOSv 47 % / NLOS 33 %; traffic 42: 33, 19 / 47 / 34).
- **Fresh replicates:** traffic 42 with training seeds **4, 5, 6**, and traffic 43 with seeds **1, 2, 3**. None of them was used in P1/P2 or in the development stage. Traffic 43 uses the VEDRA corrected campaign's parked intervals (copied, identical hash).
- **Backgrounds:** as P1/P2.

  | ID | Assignment | Configuration |
  |---|---|---|
  | B0 | cDay_rNight | unchanged_full_nominal (calibration) |
  | B1 | cDay_rDay | full_nominal |
  | B2a | cDay_rNight | full_nominal |
  | B2b | cNight_rDay | full_nominal |

- **Concept changes:** label swaps, the usual synthetic real drift in FL drift studies.
  - Onset 08:00 in city street and 08:20 in residential, with the same conversion rule as P1/P2.
  - Strength levels are chosen by the accuracy drop each swap causes on the warm models, on validation pools (`artifacts/work3/strength/strength_candidates.json`; range over the six regional domains).

  | Level | Swap | Warm-model accuracy drop | Labels changed |
  |---|---|---|---|
  | S1 | pedestrian ↔ truck | 0.7–11.4 pp (about the size of location drift) | 2–17 % |
  | S2 | traffic light ↔ traffic sign | 15–32 pp | 20–38 % |
  | S3 | car ↔ truck | 39–74 pp | 52–78 % |

  The strength actually reached in each run is measured from the logs: the accuracy drop of the region's published model on its relabelled RSU set, over the 6 rounds before vs after the onset.

- **Runs:** 78 in total.
  - No change: 4 backgrounds × 6 replicates = 24.
  - Change: {B1, B2a, B2b} × {S1, S2, S3} × 6 replicates = 54.
- **Identity check before the runs:** a traffic-43 config with logging on gives the same transitions and server hashes as with logging off (60 rounds, cDay_rNight, seed 1).

## Detectors
- **Original D1–D7:** `vehicular/detectors.py`, unchanged since P1/P2.
- **Context-aware** (`vehicular/detectors_ctx.py`):

  | Detector | Definition |
  |---|---|
  | D1c | FedAlert with one baseline per (vehicle, region), built from the vehicle's first **20** trained rounds in the region after it took the region's model (FedAlert native: 10; changed in the development stage, below). Only those "synced" rounds are evaluated, and the CUSUM restarts at each visit. The server rule (critical mass, divergence check, re-baselining after an alarm) is FedAlert's |
  | D3c | update-norm variance over synced vehicles |
  | D4c | V2V IQR over the last 30 within-region contacts |
  | D5c | as D4c, with both ends synced |

  - D3c–D5c use a robust rolling Z: median and MAD over the rounds [r − 360, r − 60).
- **All detectors:** 25 quiet rounds after an alarm; no alarms in the first 180 rounds.

## Analysis (`vehicular/discrimination_bis.py`, run once)
- **Calibration:** each detector's threshold is the smallest grid value with ≤ 0.5 alarms per region-hour on B0 without change, pooled over the 6 replicates. FedAlert and D1c are also reported at the published critical mass 0.10.
- **Measures:**
  - false alarms per region-hour for each background;
  - inflation = (FA + ε) / (FA_B0 + ε), with ε = 1 / B0 region-hours;
  - detection rate, median delay and alarms before the target, per strength and background;
  - target and window as in P1/P2 (onset or ≥ 10 % converted; 20 min).
- **Measured strength** per level, background and region.

## Gate G1-bis (B2 = mean of B2a and B2b, calibrated thresholds)
- **Problem replicated:** reported as which of D1–D3 have inflation ≥ 3. Not a condition.
- **Remedy at a level:** a context-aware detector with B2 inflation ≤ 1.5 and B2 detection ≥ 0.80 at that level.
- **Verdict:** the lowest level at which any context-aware detector meets the remedy condition.

  | Lowest level reached | Verdict | Meaning |
  |---|---|---|
  | S1 | **GO-STRONG** | separates real changes of the size of location drift |
  | S2 | **GO** | separates real changes larger than location drift |
  | S3 | **PARTIAL** | separates only gross changes |
  | none | **NO REMEDY** | no context-aware detector reaches the target |

- **Next step by verdict:** GO-STRONG or GO → freeze P3 (utility, test pools). PARTIAL or NO REMEDY → report and decide with the author.

## Reading rules (declared now)
- The verdict is read from this analysis only. Thresholds and detector definitions are not changed after any P1/P2-bis outcome is seen.
- Original-detector results on the new replicates are reported as a replication of P1/P2.
- Per-region and per-traffic-seed breakdowns are descriptive.

## Development stage (exploratory, done before freezing)
- Development logs: P1/P2 (traffic 42, seeds 1–3, truck→car) and `dev_s2` (S2 swap on B1 / B2a / B2b, traffic 42, seeds 1–2).
- Purpose: check that the context-aware detectors respond to a non-negligible change and that swaps are injected and logged correctly.
- Any change to the detectors after the development stage is listed here before freezing.

### Development results (2026-10-11, before freezing)
- **dev_s2 sanity:**
  - all vehicles converted by the end of each run;
  - targets at the onsets (rounds 360 and 363);
  - measured S2 strength 12–35 pp (city 25–35, residential 12–16), matching the warm-model calibration.
- **At S2**, inflation from P1/P2 no-change logs; detection from dev_s2:

  | Detector | B2 inflation | Detection B2 | Detection B1 | Notes |
  |---|---|---|---|---|
  | D1 FedAlert | ×12 | 1.00 | 1.00 | — |
  | D4 V2V | ×20 | 1.00 | 1.00 | — |
  | D2 RSU | ×1.4 | 0.50 | 0.75 | — |
  | D1c, 10-round baseline | ×2.1 | 0.75 | 1.00 | — |
  | D4c / D5c | ×1.5 | 0.50 | 0.50 | city 6/6, residential 0/6; median delay ≈ 5 min |
  | D6, D3, D3c | — | ≤ 0.25 | — | — |

- **Variant grid tried (complete list):**
  - D1c baseline of 10 or 20 rounds;
  - V2V statistic IQR or median, with windows N ∈ {20, 30, 50} and either within-region or synced pairs.
- **Adopted:** D1c baseline **20 rounds** (inflation ×1.0, same detection: city 6/6, residential 4/6).
- **Unchanged:** the V2V detectors stay IQR with N = 30. Median variants never detected the change, and N = 50 raised inflation to ×3.5–4. No variant detected in residential, where moving-vehicle contacts are sparse (2–5 synced pairs per round).
- **Only these detector settings changed;** the gate, the strengths and the calibration rule did not.

## Limits
- Two traffic seeds, one city.
- Open-loop detectors.
- Label swaps are synthetic, and the measured strength depends on the region's class mix (for example, S1 is small in night residential data).
- Calibration on B0 assumes a change-free reference period exists.
