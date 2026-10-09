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

## Next
1. Read the parking-check verdict.
   - If VEDRA changes materially: decide on a corrected confirmatory VEDRA campaign before publishing.
   - Either way, work 3 runs use parked-off.
2. P0 for work 3:
   - detection logging in `main_run` (per vehicle-round signals, V2V sketches, RSU loss);
   - concept-change injection;
   - offline detectors D1–D7;
   - freeze the P1/P2 protocol (gates) before runs.
