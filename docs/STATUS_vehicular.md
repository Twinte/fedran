# Vehicular build — status and decision log

Last updated: 2026-10-02 (session with Claude). Keep this file current; it is the single place to resume from.

## 1. Research question and scope (author)

- **Core question:** is the severity of drift experienced by a vehicle governed by the difference between the datasets of the regions it crosses? Fallback if not supported: vehicle-level adaptation/retention study (RQ1/RQ2 of `docs/RESEARCH.md`).
- Main experiment = vehicle-centred campaign of `docs/protocols/vehicular_framework.md` (M0–M5). κ / global drift transmission is secondary context only (RESEARCH.md §6). The κ-centred LaTeX draft at `Downloads/John_NextEvent/conference_101719.tex` (Windows PC) conflicts with this and must be rewritten around the severity question.
- Earlier evidence (CIFAR campaigns): within a shift family severity increases with magnitude (blur 0.23 → 3.53 → 8.97 pp excess retention loss); across families it is untested because distances were not matched (package N1). The prediction study's weak result (0.465 pp, CI 0.237–0.694, below the 0.5 pp criterion) is a different question.

## 2. Where everything is

| What | Where |
|---|---|
| Repository | galactus `~/ResearchFL/fedran` (git HEAD 07df932 + **uncommitted** work of this session; remote github.com/Twinte/fedran) |
| Conda env | `fedran` (Python 3.13, torch 2.14.1+cu130) — `~/miniconda3/envs/fedran/bin/python` |
| Original archive | `~/fedran.zip` (16.5 GB; can be deleted once the author confirms) |
| Older code | `~/ResearchFL/fedmob` (κ-era framework, GitHub Twinte/fedmob), `~/ResearchFL/Similaridade` |
| Access | from the Windows PC via WSL: `SSH_AUTH_SOCK=~/.ssh/agent.sock ssh galactus` (agent: `eval $(ssh-agent -a ~/.ssh/agent.sock) && ssh-add ~/.ssh/id_ed25519_unicamp` after a WSL restart) |
| Shared server etiquette | other users (e.g. GPU 0 in use by a colleague); CPU jobs at low priority, ≤16 cores; CPU-only tools set `CUDA_VISIBLE_DEVICES=""` |

## 3. Author decisions (2026-10-02)

1. Regions = **road-class map** (primary/secondary/tertiary → `city street`; residential/living/service/unclassified → `residential`). Monaco highway occupancy for cars ≈ 0.1 %, so there is one region pair.
2. Severity range via **per-block assignment of BDD domains** (scene × time of day) to the two regions: 9 assignments (`cDay_rDay` … `cNight_rNight`).
3. Input/model: **32×32 crops + existing SmallCNN** (10 BDD categories).
4. Packet-level validation: **option C — link-level calibration** (single RSU, street segment, 1–20 cars) instead of city-scale comparison (see §7).

## 4. Built and verified (main arm, M0–M4)

Guide with all commands: `docs/guides/vehicular_main.md`. Tests: **60 pass** (`python -m pytest tests`).

- **Traffic:** MoST b29b2f6, SUMO 1.14.0 (`.vendor/sumo-1.14.0`, reinstalled for galactus), seed 42, 04:00–14:00 run; window 07:00–09:00. Replicate seeds 43, 44 simulated to 09:05 (`configs/vehicular/main_most_traffic{43,44}.json`, outputs `artifacts/vehicular/main_most_traffic{43,44}/traffic`) — **not yet prepared** (run `prepare_main` with those configs).
- **BDD100K:** Supervisely export converted (`vehicular/bdd_supervisely.py`; session-prefix grouping; 1 overlapping session dropped). Crop index 1,422,649 crops. Pools: 6 domains × train/val/test in `artifacts/vehicular/main_most/bdd/pools` (`configs/vehicular/bdd_pools.json`).
- **Domain distances** (`vehicular/domains.py`, `bdd/domain_distances.json`): cross-region pairs ResNet-18 MMD 0.054–0.29 with label TV 0.20–0.28; noise floor ≈ 0.02–0.03.
- **Inputs** (`vehicular/prepare_main.py`, `artifacts/vehicular/main_most/inputs`): 12,217 eligible cars, cohort 1,000 (keyed hash), 2,169 crossings; RSUs nominal 300 m (282) and sparse 600 m (93); contacts with TR 38.901 UMi model (`vehicular/radio.py`).
- **Runner** (`vehicular/main_run.py`): 8 configurations of plan §5; warm models via `--prepare-warm 1 2 3` (validation acc 0.81–0.94, **macro acc only 0.32–0.43**).
- **M4 engineering check:** block `cDay_rNight` seed 1, all 8 configs: 2,104/2,110 crossings evaluated; paired eligible counts identical; no NaN; transfer completion ideal 100 %, nominal 60 %/66 %, sparse 19 %/22 %; determinism verified. **Only counts were inspected — no effect sizes (keep it so until the freeze).**
- Fixed during M4: GPU allocator fragmentation (expandable segments), stacked-view retention, CPU oversubscription (`FEDRAN_THREADS`, default 4).

## 5. Freeze decisions still open (author) before the main campaign (M5)

1. Primary metric: macro accuracy (recommended) vs accuracy.
2. Primary horizon: 30 / 60 / 120 s (60 s suggested).
3. Warm-up budget and learning rate — tune on validation pools only.
4. Pre-declared severity analysis (e.g. block-level retention loss ~ ResNet MMD + label TV, replication = traffic seed × training seed).
5. Training seeds per assignment (9 assignments × 3 traffic seeds × N × 8 configs).
6. Accept "deterministic re-run" instead of save/resume.

## 6. Veins / OMNeT++ (packet level)

- Image `john-veins:5.3.1-sumo1.14-fedran` on galactus (OMNeT++ 6.1 headless, Veins 5.3.1 **patched**, SUMO 1.14.0, fedran transfer module). Build: `docker/veins/build.sh` (run+commit; BuildKit DNS unreliable, `--network=host` forbidden), `patch_parking_null.py`, `build_transfer.sh`.
- **Compatibility passed** (`docs/guides/veins_compatibility.md`): needs connectAt = window start (Veins assumes SUMO time = OMNeT time), updateInterval 0.25 s, parking null-check patch, no traffic-light modules, no obstacle shadowing.
- **Transfer module** `docker/veins/fedran_transfer/` (C++): RSU beacons 0.2 s; car associates to strongest RSU (last 1 s); uploads/downloads of the model payload (625,192 B → 417 × 1,500 B fragments), unicast + ACK, resend after `sigRetriesExceeded`, MCS from IEEE 802.11-2016 10 MHz sensitivity table, app-level pacing; registry → CSV. Matched radio: SimplePathloss α = 2.1 ≡ UMi LOS, 200 mW, noise −95 dBm, RSU 6 m / car 1.5 m.
- Warm SUMO state at 07:00 (seed 42): `artifacts/vehicular/main_most/state/most_state_25200.xml.gz` (`vehicular/most_state.py`).
- City-scale comparison (`vehicular/packet_validation.py`, `docker/veins/run_validation.sh`, protocol draft `docs/protocols/packet_validation.md`) **abandoned for now**: smoke run (1.5 km square, ~300 cars, LOS) = one collision domain, 403 M events per simulated second; plus Veins MAC error "Could not find WSM in EDCA queues with WSM ID received in ACK" under load. The `eval` subset was never compared (guard file required).
- Known a priori: analytical link threshold (2 dB SNR) gives far longer range than the most robust 802.11p MCS (−85 dBm ≈ 10 dB SNR) — expect the analytical model to be optimistic in coverage.

## 7. Next: option C — link-level calibration (in progress)

Goal: check the analytical transfer abstraction (rate = 0.6 × Shannon capped at 27 Mb/s, 2 dB floor; equal sharing of RSU capacity) against Veins 802.11p for a model-sized transfer, in controlled scenarios, then calibrate `eta` / `snr_min_db` / RSU capacity if needed. Plan:
1. Synthetic SUMO scenario: one straight road, one RSU at the middle; cars at controlled distances/speeds.
2. Sweeps: distance (single car, static), number of simultaneous cars (1, 2, 5, 10, 20) near the RSU, one moving car passing the RSU.
3. Same transfer module and link budget; analytical side = `replay_transfers_indexed` with the same geometry.
4. Outputs: completion time vs distance, effective throughput, sharing with N cars; fit eta / threshold; report.
5. Paper wording if adopted: "transfer abstraction calibrated against Veins at link level; city-scale contention modelled analytically".

### 7.1 Progress on option C (2026-10-02)

Code: `vehicular/linklevel.py` (`make` → `artifacts/vehicular/linklevel/<case>`, `analyze` → `linklevel_summary.json`), Veins runner `docker/veins/run_linklevel.sh` (run with `--userns=host --user $(id -u):$(id -g)`, mount the linklevel dir at `/root_ll`). 17 cases: E1 distance 30–1000 m, E2 1/2/5/10/20 cars at 60 m + 8 m spacing, E3 moving car 13.9 m/s. Each case runs in seconds.

Findings so far (calibration data, not blinded):
- Pace 1.5 (first try): single-car latency 0.47 s = exactly the app pacing -> measured the app, not the MAC. Discarded.
- Pace 0.8, unbounded MAC queue: single car <=100 m 0.29 s (~17 Mb/s effective at 27 Mb/s MCS), 200–300 m 0.52–0.56 s, 400 m 0.67 s, 500 m 0.95 s, 600 m ~1.7 s, 700 m ~3.4 s, >=800 m fails. Analytical: flat 0.42 s up to 700 m (12 Mb/s RSU-capacity cap binds), fails >=800 m only because of `max_range_m = 800`. E2: 2 cars 0.6 s vs 0.83 s; 5 cars up 3.1 s / down 5.5 s vs 3.2 s; 10 cars Veins collapse 0/30 (stale multi-round MAC backlog: unbounded queue + overload), 20 cars both fail.
- Pace 0.8 + MAC queue 8: collapse fixed (10 cars: 27/30 down, 9/30 up vs analytical 30/30) but single-car latency inflated to 1.4–2.0 s by drops + 0.5 s resend wait -> again app-dominated. Discarded.
- Interim conclusions: the analytical layer is distance-insensitive (pessimistic near the RSU, optimistic at 500–700 m, up to ~8x at 700 m) and its equal-share abstraction is optimistic under heavy load (>=10 simultaneous transfers). Coverage edge (~800 m) matches only through the `max_range_m` cut-off; the SNR floor of 2 dB alone would give ~1.8 km.
- **Credit-based flow control implemented** (window 4 frames, clocked by `sigSentPacket`; MAC queue 8 as safety). Clean, MAC-limited results (3 rounds each):
  - E1 single car, Veins (down/up s): ≤100 m 0.30/0.29 (~17 Mb/s eff., MCS 27); 200–300 m 0.54/0.52 (~9.6, MCS 12); 400 m 0.71/0.66 (~7.3, MCS 9); 500 m 1.03/0.95 (~5, MCS 6); 600 m 3.09/2.02; 700 m 5.03/3.32; ≥800 m fail. Analytical: flat 0.42 s up to 700 m, fail ≥800 m.
  - E2 sharing (Veins down/up vs analytical): 2 cars 0.59/1.68 vs 0.83; 5 cars 4.13/3.37 vs 3.17; 10 cars 8.21/7.06 vs 7.34 (all complete both sides); 20 cars both fail.
  - E3 moving: Veins 10/14 rounds complete vs analytical 12/14.
  - **Conclusion:** aggregate RSU capacity (12 Mb/s) is consistent with 802.11p under contention; the per-link rate is not — Shannon x 0.6 ignores distance until the 800 m cut-off. MAC efficiency vs MCS: ~0.63 at 27 Mb/s, ~0.8 at 6–12 Mb/s, ~0.4–0.55 near the sensitivity edge.
- **Calibration done (2026-10-02)** — `python -m vehicular.linklevel fit` → `artifacts/vehicular/linklevel/linklevel_fit.json`. New `rate_model="mcs"` in `radio.py` (802.11p MCS at received power x MAC efficiency T_data/(T_data+overhead)); overhead fitted on E1, RSU capacity on E2, E3 held out:
  - Fitted: **mac_overhead_s = 0.30 ms** (≈ theoretical preamble+ACK+backoff), **RSU capacity = 11 Mb/s**.
  - Typical latency error factor (exp mean |log ratio|), baseline Shannon vs calibrated MCS: E1 2.16x → **1.39x**; E2 1.22x → **1.20x**; **E3 holdout 2.20x → 1.36x**; E3 completion agreement 86 % → **89 %**. E1/E2 completion agreement 100 % both.
  - **Pending author decision:** adopt `rate_model="mcs"`, `mac_overhead_s=3e-4`, RSU capacity 11 Mb/s for the main campaign (then re-run `prepare_main` contacts and the M4 block counts before the freeze). Residual limits to report: deterministic LOS geometry only, single RSU, no shadowing; edge-of-coverage rates (600–700 m) remain the largest error.
- (done) add an `mcs` rate model to `radio.py` (rate = 802.11p MCS rate at received power x efficiency, range set by the −85 dBm sensitivity), fit efficiency on E1, check residual error on E2/E3, then decide with the author whether the main campaign adopts it (requires re-running `prepare_main` contacts before the freeze).
- (superseded) credit-based flow control in the transfer app (queue a fragment only when the MAC signals `sigSentPacket`, window W ~ 4, bounded queue as safety) so that latency is MAC/contention-limited; rerun the 17 cases; then fit the analytical rate mapping (eta, SNR floor or an 802.11p MCS-table rate, RSU capacity) and document the calibrated parameters and residual error.

## 8. Remote helpers (Windows scratchpad, recreate if lost)

- `gxf.sh FILE` — runs a local bash file on galactus in `~/ResearchFL/fedran` (sets `$PY`).
- `sync_to_galactus.sh PATH...` — tar-copies files from the local mirror `scratchpad/fedran_src` into the repo.
- PowerShell → WSL loses quotes: always put remote commands in a file.
