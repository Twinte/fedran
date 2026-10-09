# Parking check — do VEDRA's results depend on parked cars that keep learning?

Status: **written 2026-10-09 before any run** (work 3 folder, `~/ResearchFL/fedran_work3`, branch `work3`). Exploratory robustness check of VEDRA; validation pools only, so a later corrected confirmatory campaign on test pools stays clean.

## Why
- 85 % of cohort vehicle-seconds in the 07:00–09:00 window are parked (stopped ≥ 10 min).
- 666 of the 1,000 cohort cars park for at least a minute.
- VEDRA's schedule gives observations to every present vehicle regardless of speed. Parked cars therefore keep observing, training, uploading and using RSU capacity.

## Variants (same code, same seeds; only the key `main.parked_inactive` differs)

- **base** — VEDRA as run (`configs/work3/vedra_shared_base.json` = `main_most_shared.json` with its own output directory).
  - `full_nominal` reuses the 27 headroom runs in `fedran/artifacts/vehicular/main_most_shared/runs_headroom/`. These are the same code and simulation; the diagnostic field is ignored.
- **parked** — parked cars switched off (`configs/work3/vedra_shared_parked.json`).
  - **Parked** means a run of consecutive trace seconds with speed < 0.1 m/s lasting ≥ 60 s (the whole run, including its first minute).
  - **Switched off** means no observations, training, uploads or downloads while parked. The model is kept and resumes when the car moves.
  - Intervals: `vehicular/parking.py`.

## Runs (traffic seed 42, validation pools, run tag `parkcheck`)
- 9 assignments × training seeds 1–2.
- **base:** `unchanged_full_nominal` and `local` → 36 runs.
- **parked:** `full_nominal` (with `--diag-candidates`), `unchanged_full_nominal` and `local` → 54 runs.
- GPU 1 only, 6 in parallel, nice 19.
- **Identity check first:** with the key absent, a 60-round `cDay_rNight` seed-1 `full_nominal` run of the base config must reproduce `runs_hdr_id_a` exactly (transitions and server hashes).

## Measures (`vehicular/parkcheck_analysis.py`, run once after all runs)

| ID | Measure | Definition | "Material change" (base → parked) |
|---|---|---|---|
| M1 | Severity slope | VEDRA primary: arrival gap (full − control) at the 60 s horizon, OLS on ResNet MMD over the 9 assignment means; pp over the MMD span | \|Δ\| > 2.5 pp, or the sign of the slope changes |
| M2 | Collaboration benefit | absolute destination accuracy at 60 s, full − local, mean over assignments | sign changes, or \|Δ\| > 1.5 pp |
| M3 | Recovery | day–night crossings still in the destination: share of the arrival drop closed by 30 s (full) | \|Δ\| > 15 percentage points |
| M4 | Forgetting | day–night source retention loss at 60 s (full) | \|Δ\| > 3 pp |
| M5 | Headroom | day–night H(R_ant) of `headroom_check.md` | descriptive; GREY/GO/NO-GO label reported |
| M6 | Transfers | upload / download completion share (full) | descriptive |

**Reported alongside:**
- absolute levels (source before, destination at arrival / 30 / 60 s);
- trained vehicle-rounds;
- parked vehicle-rounds.

**Decision rule:**
- If any of M1–M4 changes materially, VEDRA's numbers depend on the parked-car assumption. The recommendation is then a corrected confirmatory campaign (frozen, test pools) before publication.
- Otherwise, the check is reported as a robustness result, with parked-car handling stated as a model choice.
- Thresholds are about half the width of the corresponding VEDRA confidence intervals.

## Limits
- One traffic seed and 2 training seeds: a screening check, not a replication.
- Validation pools.
- The 60 s parking threshold is a modelling choice. Real cars may stay on at short stops longer than that, or switch off sooner.
