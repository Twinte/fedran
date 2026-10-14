# Work 3 — drift discrimination under vehicular mobility: status

Single place to resume this study. VEDRA's own status stays in `fedran/docs/STATUS_vehicular.md`; §6 there has the history up to the pivot.

## Where things are

| What | Where |
|---|---|
| Galactus checkout (all work 3 runs and outputs) | `~/ResearchFL/fedran_work3`, git worktree of the fedran repo, branch `work3` (pushed to github.com/Twinte/fedran) |
| Outputs | `fedran_work3/artifacts/work3/` (real directory) |
| VEDRA data | `fedran_work3/artifacts/vehicular` → symlink to `fedran/artifacts/vehicular`, read only. The `inputs` and `warm` links inside `artifacts/work3/vedra_shared*` point there |
| Local folder (this one) | `docs/` = plan; `src/` = mirror of edited files; `helpers/` = `gxw.sh` (run a local script on galactus in fedran_work3), `push.sh` / `pull.sh` (mirror ↔ galactus) |
| How to call the helpers | From Git Bash: `MSYS_NO_PATHCONV=1 wsl bash -lc "cd .../work3_drift_discrimination/helpers && bash gxw.sh <script>"`. If SSH fails, re-add the key in WSL (`ssh-add`) |
| Plan | `docs/work3_drift_discrimination_plan.md` (draft; advisors agreed with the reframing 2026-10-09) |
| FedAlert reference code | github.com/Twinte/FedAlert (`core/fedalert.py`) |

## Decisions
- **2026-10-09, advisors:** reframe as "which drifts deserve adaptation". Concept change default: truck → car labelling rule. Gate thresholds of the plan's §7 stay the defaults until frozen before P1.
- **V2V link model:** 3GPP TR 37.885 Urban.
  - Same street (OSM way id before `#`) → LOS / NLOSv; different streets → NLOS.
  - Sensitivity −85 dBm.
  - Median reach ≈ 77 m across streets, ≈ 580 m same street behind vehicles.
  - Code: `vehicular/v2v.py`; output `artifacts/work3/v2v/contacts_v2v_traffic42_all.parquet` (built before the parking check, includes parked cars; to rebuild with `_moving`).

## Parking check (running)
- **Finding:**
  - 85 % of cohort vehicle-seconds are parked.
  - 666 of 1,000 cohort cars park.
  - VEDRA lets parked cars observe, train, upload and use RSU capacity.
- **Protocol:** `docs/protocols/work3_parkcheck.md` (written before runs; commit `3079760`).
- **What runs:** base vs parked-switched-off, validation pools, traffic 42, seeds 1–2, 90 runs.
- **Started:** 2026-10-09 07:43.
- **Files:** script `scratch/parkcheck.sh`, log `scratch/logs/parkcheck.log`; the analysis runs automatically → `artifacts/work3/parkcheck/parkcheck_analysis.json`.
- **Identity check:** base config reproduces VEDRA bit for bit.
- **Smoke run (60 rounds, parked off):** 80 % of vehicle-rounds skipped; upload completion 94 % (VEDRA ≈ 50 %).

- Progress 08:04: 6/90 runs done (~16 min each, 6 parallel) → expected end ≈ 11:45.

## P0 engineering (done in the local mirror and tested in `fedran_work3/scratch/stage`; NOT yet in the work3 checkout — pushed after the parking check so the running campaign's code does not change)
- `vehicular/detection_log.py`: concept change (`main.concept_change`) and logger (`--log-detection`, `main.detection`). Signals logged: per vehicle-round, V2V cosine (exact + 256-value sketch), RSU loss.
- `vehicular/detectors.py`: D1–D7 offline.
- `vehicular/discrimination_analysis.py`: calibration to ≤ 0.5 FA per region-hour on B0, FA inflation, detection, gate G1.
- Protocol draft `docs/protocols/work3_p12.md` (to freeze before runs).
- **Moving-only V2V contacts:** `artifacts/work3/v2v/contacts_v2v_traffic42_moving.parquet`. 78 moving cohort cars present per round; 33 contacts per round; median distance 87 m; states LOS 19 % / NLOSv 47 % / NLOS 34 %.
- **Stage tests:**
  - Logging on/off gives identical transitions, hashes and logs.
  - Sketch vs exact cosine: r = 0.91.
  - The change converts vehicles as designed.
  - In a 300-round smoke run with onset at round 200, D4r/D5 alarm 10 rounds after onset; FedAlert at native critical mass alarms constantly (calibration needed); FedDAA share 0.06 → 0.43 after onset.
  - Logging slows runs: 300 rounds ≈ 9 min under load.

## Next
1. Read the parking-check verdict.
   - If VEDRA changes materially: decide on a corrected confirmatory VEDRA campaign before publishing.
   - Either way, work 3 runs use parked-off.
2. P0 for work 3:
   - detection logging in `main_run` (per vehicle-round signals, V2V sketches, RSU loss);
   - concept-change injection;
   - offline detectors D1–D7;
   - freeze the P1/P2 protocol (gates) before runs.

## Parking check RESULT (2026-10-09 11:20; `artifacts/work3/parkcheck/parkcheck_analysis.json`)
- 90/90 runs ok. The first analysis attempt failed: a missing `bdd` data link in the work3 output dirs. Link added; the analysis then ran once.
- **Verdict: material** (M1, M3, M4) → VEDRA's numbers depend on parked cars; corrected confirmatory campaign recommended.

| Measure | base (VEDRA as run) | parked off |
|---|---|---|
| M1 severity over MMD span | 7.7 pp [4.7, 10.8], p 0.0005 | **4.2 pp [2.6, 5.8], p 0.0004** (still supported) |
| Day–night arrival gaps | 5.6–8.9 pp | 2.4–5.0 pp |
| M2 collaboration benefit at 60 s (full − local) | 2.6 pp | 3.7 pp |
| M3 share of drop closed by 30 s | 89 % | 61 % |
| M4 day–night forgetting at 60 s | 5.5 pp | 1.5 pp |
| M5 headroom (R_ant) | GREY 2.26 | NO-GO 0.78 |
| Upload completion | 50 % | 94 % |
| Absolute, full: before / arrival / dest60 | 71.7 / 68.2 / 71.4 | 73.1 / 71.4 / 72.5 |
| Trained vehicle-rounds per run | 388 k | 56 k (332 k parked skipped) |

- Reading (hypothesis): parked cars, static on region-specific data, dominated the regional servers → more specialized servers → larger arrival gaps and forgetting. Collaboration still helps, more so without them.
- P1/P2 frozen and launched 2026-10-09 11:25 (commit 7e6f57c). **Attempt 1: 20/24 failed with CUDA OOM.** Each logging run needs about 12–14 GB; 6 ran in parallel while another user held 12.8 GB of GPU 1. Log kept as `scratch/logs/p12_attempt1_oom.log`. **Relaunched 2026-10-10 11:52 with 4 in parallel;** finished runs are skipped (deterministic re-run, protocol unchanged).
- Work 3 P1/P2 uses parked-off (unchanged plan). The corrected VEDRA campaign awaits an author decision.

## P1/P2 RESULT (2026-10-10 18:33; `artifacts/work3/p12/p12_analysis.json`)
- **Run history:** attempt 2 also failed. The cause was a GPU memory leak in the logger: views kept whole group tensors alive. Fixed in `294d411` (copies; simulation identical; logged values bit-identical except exact cosine ≤ 6e-8). All 24 runs ok; the analysis ran once.
- **GATE G1: PROBLEM, NO REMEDY.**
  - **Problem:** FedAlert (calibrated to 0.44 FA per region-hour on B0) gives 6.3–7.0 on day–night → inflation ×12; magnitude ×3.5. FedAlert at native settings alarms 14 times per region-hour everywhere.
  - **No remedy:** V2V statistics inflate too: D4 ×20 (FA 2.0–2.2/rh), D4r ×12.5, D5 location-conditioned ×13. Conditioning on location as defined did not help.
  - **Detection of truck→car at matched FA is weak for all detectors.** On B2: D4 0.83 (but with high FA), FedAlert 0.50, D7 0.50, D4r/D5 0.42, D3 0.08, D2 RSU 0.00, D6 FedDAA 0.00 (FedDAA and RSU do not inflate, but do not detect).
  - Inflation ratios rest on small B0 counts (ε = 1/9). The absolute FA rates are the robust part: ~0 on B0 vs 1–7 per region-hour on day–night.
- **Exploratory, post hoc** (`helpers/x1_explore.sh`; same logs, not confirmatory): gating out vehicles within K rounds after a crossing, and requiring both V2V updates to be fresh.

  | Gate | FedAlert | D5 | D3 |
  |---|---|---|---|
  | K = 0 (fresh V2V updates only) | ×15 | ×8 | — |
  | K = 6 | ×12 | ×5.5 | ×1.5, detection ≈ 0 |
  | K = 12 | ×2.7, B0 FA rises to 1.4 | ×4.5 | — |

  Partial relief only. FedAlert stays inflated long after crossings, probably because each vehicle's baseline comes from the region where it calibrated. V2V disagreement stays higher within regions in day–night assignments.
- **Status:** awaiting the author's direction on the redesign (see chat 2026-10-10).

## Redesign after G1 (author approved 2026-10-11: "go ahead with the redesign and the class check")

### Class-support check (BDD100K crop index, all splits; `artifacts/work3/classcheck/bdd_class_support.json`)
- **No class is absent** from any scene or time of day; scenes differ only in proportions.
  - Pedestrians: 12.5 % of crops in city day, 5.5 % in city night, 1.1–3.5 % in residential, 0.6–1.7 % on highway.
  - Rider, bicycle and motorcycle stay below 1 % everywhere; train is about 0.01 %.
- **Reading:** BDD100K offers rare-class shift, not new classes. A "never seen class" axis needs another dataset (e.g. IDD: auto-rickshaw, animal) or artificial withholding. Not part of the redesign.

### Development findings (exploratory, on P1/P2 logs)
- **Causes of inflation:**
  1. FedAlert's per-vehicle baseline comes from the start region. Training loss is ~0.9 in night residential data vs 0.35–0.6 elsewhere.
  2. The V2V 3-round window gives 2–5 synced residential pairs per round, so the estimate is noisy and its noise depends on the region.
  3. Loss rises during 07:00–07:30, so a fixed burn-in reference is biased.
- **Context-aware detectors** (`vehicular/detectors_ctx.py`, commit c010869): per-(vehicle, region) FedAlert baselines on synced rounds (D1c); count-window V2V IQR (last 30 contacts; D4c / D5c); robust rolling Z over [r−360, r−60) (D3c–D5c).
  - On the P1/P2 logs, B2 inflation: D1c 2.1 (residual alarms all in residential), D3c 2.0, D4c / D5c 1.5.
  - Detection of truck→car: 0 for all.
- **Truck→car is negligible:** on warm models it moves accuracy by −0.6 to +0.4 pp (trucks are 1–4 % of crops), far below the location drift (day–night arrival gap 4.2 pp). P1/P2 tested detection on a change that barely changes the model.
- **Strength candidates** (warm models, validation pools; `artifacts/work3/strength/strength_candidates.json`), accuracy drop per domain:

  | Swap | Accuracy drop | Labels changed |
  |---|---|---|
  | pedestrian ↔ truck | 0.7–11.4 pp | 2–17 % |
  | light ↔ sign | 15–32 pp | 20–38 % |
  | car ↔ truck | 39–74 pp | 52–78 % |

  Merges (truck→car, pedestrian→car) barely move accuracy; macro accuracy is not a usable strength measure for merges.
- **Traffic 43 setup:** `configs/work3/vedra_shared_parked_t43.json` (parked intervals copied from VEDRA corrected, same hash). V2V moving contacts `contacts_v2v_traffic43_moving.parquet`: 34 contacts per round, LOS 20 / NLOSv 47 / NLOS 33 % (traffic 42: 33, 19 / 47 / 34).
- **Development runs** `dev_s2` (S2 swap; B1 / B2a / B2b; traffic 42 seeds 1–2; 6 runs) launched 11:28 to check the detectors respond before freezing.
- **Draft protocol:** `docs/protocols/work3_p12bis.md`. Analysis: `vehicular/discrimination_bis.py`. Prep script: `helpers/s15_bis_prepare.sh`.
- **Development results** (dev_s2, S2): measured strength 12–35 pp.

  | Detector | B2 inflation | Detection B2 | Detection B1 |
  |---|---|---|---|
  | FedAlert | ×12 | 1.00 | — |
  | D1c, 10-round baseline | ×2.1 | 0.75 | 1.00 |
  | D4c / D5c | ×1.5 | 0.50 | — |

  D4c / D5c detect 6/6 in city and 0/6 in residential, where contacts are sparse.
- **Tuning grid** (listed in the protocol): adopted D1c baseline 20 rounds (inflation ×1.0, same detection). V2V settings unchanged.
- **P1/P2-bis:** freeze, commit and push, then launch 78 runs (8 parallel, GPU 1). The analysis runs automatically → `artifacts/work3/p12bis/p12bis_analysis.json`. Log: `scratch/logs/p12bis.log`.

## P1/P2-bis RESULT (runs 2026-10-11 12:10–15:18; 78/78 ok; `artifacts/work3/p12bis/p12bis_analysis.json`, frozen at 042bfe8)
- **GATE G1-bis: PARTIAL** — context-aware detectors separate only gross real changes by the frozen rule.
  - D1c is the only context detector reaching the remedy, at S3: B2 inflation 0.83, detection 0.92.
  - D1c detection at S2 is 0.75 and at S1 0.67, just below 0.80.
- **Replication of the original detectors:**

  | Detector | B2 inflation | Notes |
  |---|---|---|
  | FedAlert | ×11.8 | replicated; 6–7 FA per region-hour; a false alarm falls in a 20-min window by chance 87–90 % of the time on B2, so its 100 % detection is mostly chance |
  | D4 fleet-wide V2V | ×11 | — |
  | D4r / D5 | ×1.3–1.4 | P1/P2 gave ×12–13: did NOT replicate; the P1/P2 ratios rested on B0 ≈ 0 with ε = 1/9 |

- **Context detectors:**
  - **D1c:** FA 0.22–0.50 per region-hour on every background (B0 0.44); chance hit 7–15 %.
  - **D4c / D5c:** inflation ×4.0 / ×2.5 by the frozen ratio, but absolute FA 0.06–0.22 per region-hour with B0 = 0, so the ratio is unstable at zero denominators. Detection S1 0.17, S2 0.375, S3 1.0. Even judged by absolute FA, the verdict is unchanged (only S3).
- **Descriptive breakdown** (`p12bis_detail.txt`; 6 runs per cell, B1 + B2a + B2b pooled = 18 per level):

  | Level | D1c city | D1c residential | D2 RSU residential on B2 |
  |---|---|---|---|
  | S1 | 18/18 | 7/18 | 0/12 |
  | S2 | 18/18 | 11/18 | 0/12 |
  | S3 | 15/18 | 18/18 | 12/12 |

  - D2 detects city 6/6 in every cell.
  - **Reading (hypothesis):** the change starts in the city (08:00). Converted vehicles carry it into residential before its own onset (08:20), so there it arrives gradually. Vehicles that converted elsewhere also build their residential baseline after the change. This is a structural blind spot of per-vehicle baselines; only population-level comparisons can see it.
- **Measured strength:** S1 city 3.8–12 pp, residential 3–4.7; S2 city 25–34, residential 13–16.
  - S3 is ill-defined: residential is negative (−67 to −76) because spillover had already flipped the residential model before its onset; city 13–35, below the warm-model 39–47 because the published model adapts within the 6-round window.
  - The warm-model calibration is the cleaner strength measure.
- **Status:** per protocol, PARTIAL → report and decide with the author.

## P3 (author chose option 2, 2026-10-12): alarm-triggered adaptation
- **Engineering** (commits de05514, 7f25a42): `vehicular/adaptation.py`.
  - Policies continuous / frozen / triggered (FedAlert protocol: monitoring, 15 mitigation rounds, re-baselining) / oracle / always.
  - Online D1 / D1c identical to offline (9 tests).
  - Per-vehicle evaluation on each vehicle's own rule.
  - With policy continuous, VEDRA is bit-identical (checked twice).
- **Readiness** (validation pools, traffic 42 seed 1; `helpers/x8_p3_ready.sh`, `x9_strength_smoke.sh`):
  - Thresholds in monitoring mode: D1 0.52 (inflation ×23), D1c 0.68 (×1.6).
  - With VEDRA training no policy recovers from S2 (after-onset accuracy 45–47 % vs 80 % without change), so mitigation must train strongly.
  - lr 0.03 × 5: oracle 55.8 %, always 62.3 % after S2; but always loses 7.5 pp with no change (72.9 vs frozen 80.4). False adaptation is harmful.
- **Protocol draft:** `docs/protocols/work3_p3.md` (S2 primary; four criteria; 204 test runs). Launcher `helpers/s20_p3_freeze_launch.sh`, waiting for author approval.
- **D2 and Flash added** (author 2026-10-12; commit 59b7433; 20 tests pass).
  - D2 in monitoring mode is an onset oracle (RSU loss SD 0 with frozen servers; λ 0.001; fired at rounds 360 and 480 on S2; never without change).
  - Flash: β1 0.9, β2 0.99, τ 1e-3 (FedAdam defaults; no public code); η_g grid on validation pools → 0.003. It behaves like `always`: S2 whole-run 65.9 %, no change 72.0 % (frozen 80.4 %).
- **Protocol** now has 8 policies and 276 test runs (~10 h, 10 parallel). Awaiting author approval to freeze and launch (`helpers/s20_p3_freeze_launch.sh`).

## P3 RESULT (runs 2026-10-12 10:46–23:37; 276/276 ok; `artifacts/work3/p3/p3_analysis.json`; frozen at 7fca52f)
- **VERDICT: ADAPTS, BUT FALSE ADAPTATION COSTS.**

  | Criterion | Result | Met |
  |---|---|---|
  | pays_S2 | +9.97 pp [7.18, 12.76], 12/12 | ✔ |
  | cheaper_S2 | upload ratio vs D1 0.42 | ✔ |
  | non_inferior_S2 | D1c − D1 −0.46 [−1.02, +0.09] | ✘ |
  | safe_nochange | D1c − frozen −1.05 [−1.73, −0.36] | ✘ |

- **Whole-run accuracy (%) / uploads:**

  | Policy | No change | S1 | S2 | S2 uploads |
  |---|---|---|---|---|
  | frozen | 72.7 | 60.6 | 53.1 | 0 |
  | continuous | 73.9 | 58.8 | 57.2 | 52,738 |
  | always | 71.4 | 65.7 | 67.1 | 52,738 |
  | Flash | 71.5 | 64.7 | 67.0 | 52,738 |
  | D1-triggered | 71.6 | 63.3 | 63.5 | 3,873 |
  | D1c-triggered | 71.7 | 63.3 | 63.1 | 1,610 |
  | D2-triggered | 72.7 | 63.8 | 63.0 | 1,000 |
  | oracle | — | 63.6 | 63.4 | 1,010 |

- **Readings:**
  1. Adaptation pays: D1c-triggered over frozen +2.7 at S1 and +10.0 at S2, 12/12 each.
  2. D1c timing equals the oracle (−0.3, CI includes 0) and D2 (+0.04 at S2), with vehicle signals only.
  3. Detection saves communication rather than accuracy: about 3 % of the uploads of Flash / always and 19–42 % of D1's. Continuous strong adaptation stays 4 pp more accurate at S2; D1c gets about 70 % of Flash's gain.
  4. False adaptation costs accuracy in the residential region only (see breakdown). Superseded reading: "about 0.6 pp per episode" is not supported, since the cost is not proportional to the number of episodes. The 0.5 FA per region-hour calibration budget (about 1.5 false episodes per run, all in residential) does not fit a 0.5 pp margin (design lesson; not retuned).
  5. Without change, gentle continuous training helps (+1.2 vs frozen) while strong continuous training hurts (−1.2 to −1.3).
- **Next:** descriptive breakdowns by direction and traffic seed, then the write-up.
- **Descriptive breakdown** (`artifacts/work3/p3/p3_breakdown.txt`):
  - **Region decides.**
    - Without change, all false episodes of D1 and D1c are in residential (city 0.0). D1c vs frozen: city +0.01, residential −4.65.
    - always and Flash also lose about 7 pp in residential without change; the city is unharmed.
    - Under change, D1c vs frozen: city +4.7 (S1) and +12.2 (S2), 12/12; residential −4.1 (S1; the oracle −1.4) and +2.3 (S2).
    - Reading (hypothesis): strong retraining with the few moving vehicles of residential overfits the regional model. Whether a drift deserves adaptation depends on the region's data volume as well as the drift.
  - **Traffic seeds agree:** D1c vs frozen at S2 is +9.8 (t42) and +10.1 (t43); vs Flash −3.9 for both.
  - **Direction:** S2 gain is +14.0 night→day (B2b) vs +5.9 day→night (B2a). D1c − D1 differences sit in residential at S2 (−2.0), where D1's many episodes happen to help.
  - **Episodes vs no-change cost** (D1 + D1c pooled): 1 → −0.6, 2 → −1.5, 3–5 → −0.3, ≥ 11 → −2.6 pp (small n). Not proportional.

## Literature pass (2026-10-13; `docs/work3_literature.md`) and outline (`docs/work3_paper_outline.md`)
- **Novel as far as found:**
  - location-drift inflation of FL detectors under realistic mobility;
  - context-conditioned detection;
  - the blind spot for mobility-spread changes;
  - the region-dependent cost of false adaptation.
- **NOT novel:** detection-triggered retraining saves communication vs continuous training (DareFL, IFIP Networking 2024, vehicular pQoS: 70–76 %; also Zhou BigData 2024, FLARE, FLAME). P3's communication result is framed as consistent with and extending DareFL.
- **Correction:** do not call D2 "FLAME-style"; describe it as server-side validation monitoring.
- **Same community:** FedPredict-Dynamic (Capanema, da Costa, Silva, Villas, Loureiro; DCOSS-IoT 2024) names visited geolocations as a drift cause; cite it.
- **Figures and tables** (commit 5438ab9): `vehicular/work3_figures.py` writes `artifacts/work3/figures/` (local copy `figures/`):

  | File | Content |
  |---|---|
  | `fig_w3_inflation` | false alarms per region-hour, original vs context |
  | `fig_w3_detection` | detection by strength × region, with chance level |
  | `fig_w3_frontier` | accuracy vs uploads |
  | `fig_w3_region` | city vs residential gain/cost |
  | `fig_w3_timecourse` | S2 accuracy over time |
  | `tables_w3.md` | strength table and P3 table |

  - Caption notes for the frontier figure: zero uploads are drawn at 30; without change, the RSU marker hides never-adapt (identical); at S2, Flash hides always (67.0 vs 67.1).

## Strengthening for Q1 (author 2026-10-13: "better to strengthen"; scope C + A)
- **Highway as a third region: infeasible** (0.0 % of vehicle time in MoST). Chosen instead:
  - C: traffic seed 44 and more domain pairs in the two-region setup;
  - A: **district regions**: K = 4 strips of equal drivable length along the network's principal axis (`artifacts/work3/districts/strips.json`, declared before any learning run).
  - Districts give 8 / 16 / 22 / 32 moving vehicles per 10 s, about 1,600 crossings per run, and are stable across traffic seeds 42–44.
- **Done** (commit 5c6f541): N-region support in main_run / detection_log / adaptation / detectors.
  - Two-region runs, logs (incl. dtypes), offline alarms and P3 evaluation verified identical to the pre-refactor code; 22 tests pass.
  - `vehicular/districts.py`; traffic-44 config and V2V contacts.
- **Running** (`scratch/logs/districts_build.log`): district inputs `artifacts/work3/districts/inputs_t{42,43,44}`. Visits are done; radio contacts were still being built at the last check.
- **In progress, local mirror only, NOT pushed or tested:**
  - `detection_log.py` logs `pub_errors` (published model's errors on each batch);
  - `detectors.py` adds D8 = DDM (DareFL's detector) offline: `d8_series`, `ddm_alarms`, handled in `alarms_at` / `detector_alarms`.
- **Next:**
  1. Online DDM in `adaptation.py` (+ main_run rows need "errors" and "n") with an equivalence test; check that pub_errors logging leaves the simulation identical.
  2. Method, validated retraining: after a mitigation, keep the new regional model only if its loss on vehicles' fresh batches (own labels) over the next 6 rounds is lower than the pre-mitigation model's; else roll back. Policies trig_D1c_val (ours) and trig_D1_val (ablation).
  3. District configs: assignments (domains per district) and onset roll-out (e.g. D3 08:00 → D0 08:30), declared before runs.
  4. Readiness on validation pools: calibrate D1 / D1c / D2 / D8 thresholds in monitoring mode for districts and two regions; smoke-test the method.
  5. Protocol P4 (test pools), author approval, freeze, launch.

## Paper draft (started 2026-10-13; author: follow Joahannes da Costa's writing, MARINA paper, IEEE T-ITS 2023)
- **Where:** `paper/` (main.tex, references.bib copied from the VEDRA article + work 3 entries, IEEEtran.cls, figures/). No LaTeX locally: the author compiles on Overleaf.
- **Structure** (same as the VEDRA article): Introduction (three key issues: location drift, drift propagation, adaptation cost) → Related Work (three perspectives + Table I) → System Model (P1 problem: max accuracy s.t. uploads ≤ ε·continuous and no-drift safety margin m) → the mechanism → Performance Evaluation → Conclusion.
- **Mechanism name:** placeholder `\sysname` = CARAVAN (Context-AwaRe drift detection And VAlidated adaptatioN); to confirm with the authors.
- **Written:** intro, related work, system model, mechanism (Algorithms 1–2, cost), simulation environment, results of Study 1 (P1/P2-bis) and Study 2 (P3).
- **Waiting for P4:** Study 3 design paragraph, results "Validated adaptation across regions", lessons, limitations, conclusion, abstract, ε value. Placeholders are red `\res{}` / `\todo{}`.
- **Other TODOs:** Fig. 1 diagram; figure of the two region layouts; relabel "FedAlert ctx"/"on context alarms" in work3_figures.py; bib entries marked VERIFY (Crossref from galactus); FedAlert and VEDRA citation entries; Table I cells marked VERIFY.

## P4 (frozen 0df42e4, launched 2026-10-13 13:31 galactus time; author: "Freeze and launch")
- Protocol `docs/protocols/work3_p4.md`; 468 test-pool runs, 10 parallel on GPU 1, ~20 h → expected end ≈ 2026-10-14 09:00–10:00.
- Log `scratch/logs/p4.log` (per-run logs `scratch/logs/p4runs/`); analysis runs automatically → `artifacts/work3/p4/p4_analysis.json`; re-running `scratch/p4.sh` skips finished runs.
- Readiness before freezing: ready4 (D1c could not meet the budget in small districts; rollback loop) → fixes (commit 89fc2aa: D1c ≥ 5 reporters, rollback backoff) → ready5 re-check (D1c τ 0.42; validation +0.34 pp without change, −0.3 at S2; remaining no-change cost −0.32 pp). Expected: C2, C3, C5 likely; C1 borderline; C4 unknown.

## P4 RESULT (runs 2026-10-13 13:31 → 2026-10-14 10:41; 468/468 ok; `artifacts/work3/p4/p4_analysis.json`; frozen at 0df42e4)
- **VERDICT: VALIDATION DOES NOT HELP** (C1 safe ✔ −0.19 [−0.43, 0.04]; C2 pays ✔ +8.26 [6.61, 9.92] 18/18; C3 validation helps ✘ −0.06 [−0.35, 0.24]; C4 non-inferior to DDM ✘ −0.24 [−1.32, 0.83] (interval too wide, not shown worse); C5 cheap ✔ 2.8 % of Flash).
- **Why C3 failed:** D1c (≥ 5 reporters, τ 0.42) is already safe on its own (−0.13 without change; 2.3 episodes per run, 0.5 on road), so validation has little to undo (rolled back 32/38 without drift; kept 48/57 after onsets at S2). With FedAlert (18 episodes, −2.53) validation recovers +2.22 [1.27, 3.17], 16/18. Under drift validation is neutral.
- **Descriptive:** vs DDM equal accuracy with ~half the uploads; DDM −1.38 without change on road. Flash +2.49 over CARAVAN at S2 but −3.63 without change (−10.5 in one district), 35–100× uploads. Oracle (single onset adaptation) −2.83 vs CARAVAN on districts at S2. Gains grow with vehicles per region (confounded with onset order).
- **Author decision 2026-10-14:** honest reframing: context-aware detection is what makes adaptation safe and cheap; validation = safety net for false-alarm-prone detectors. Paper filled (`paper/main.tex`): Study 3 design and results (Tables tab:p4, tab:criteria; Figs fig_w3_p4_frontier, fig_w3_p4_regions), lessons, limitations, conclusion, abstract (≈250 words). Remaining TODOs: Fig. 1 diagram, figure of the two layouts, bib VERIFY entries, FedAlert/VEDRA citations, Table I VERIFY cells, mechanism name.
