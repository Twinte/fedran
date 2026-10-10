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
