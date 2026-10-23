# Vehicular build — status and decision log

Last updated: 2026-10-03 (session with Claude). Keep this file current; it is the single place to resume from.

## 1. Research question and scope (author)

- **Core question:** is the severity of drift experienced by a vehicle governed by the difference between the datasets of the regions it crosses? Fallback if not supported: vehicle-level adaptation/retention study (RQ1/RQ2 of `docs/RESEARCH.md`).
- Main experiment = vehicle-centred campaign of `docs/protocols/vehicular_framework.md` (M0–M5). κ / global drift transmission is secondary context only (RESEARCH.md §6). The κ-centred LaTeX draft at `Downloads/John_NextEvent/conference_101719.tex` (Windows PC) conflicts with this and must be rewritten around the severity question.
- Earlier evidence (CIFAR campaigns): within a shift family severity increases with magnitude (blur 0.23 → 3.53 → 8.97 pp excess retention loss); across families it is untested because distances were not matched (package N1). The prediction study's weak result (0.465 pp, CI 0.237–0.694, below the 0.5 pp criterion) is a different question.

## 2. Where everything is

| What | Where |
|---|---|
| Repository | galactus `~/ResearchFL/fedran` (git HEAD 1243863, local only — not pushed; 2026-10-03 config/status changes uncommitted; remote github.com/Twinte/fedran) |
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
5. (2026-10-03) **Calibrated radio adopted** for the main campaign: `radio.params = {"rate_model": "mcs", "mac_overhead_s": 0.0003}`, `rsu_capacity_bps = 11e6` in all three traffic configs. Stochastic LOS + shadowing of the UMi model kept (the calibration fitted only the rate mapping).

## 4. Built and verified (main arm, M0–M4)

Guide with all commands: `docs/guides/vehicular_main.md`. Tests: **61 pass** (`python -m pytest tests`).

- **Traffic:** MoST b29b2f6, SUMO 1.14.0 (`.vendor/sumo-1.14.0`, reinstalled for galactus), seed 42, 04:00–14:00 run; window 07:00–09:00. Replicate seeds 43, 44 simulated to 09:05 (`configs/vehicular/main_most_traffic{43,44}.json`, outputs `artifacts/vehicular/main_most_traffic{43,44}/traffic`) — prepared 2026-10-03 (see below).
- **BDD100K:** Supervisely export converted (`vehicular/bdd_supervisely.py`; session-prefix grouping; 1 overlapping session dropped). Crop index 1,422,649 crops. Pools: 6 domains × train/val/test in `artifacts/vehicular/main_most/bdd/pools` (`configs/vehicular/bdd_pools.json`).
- **Domain distances** (`vehicular/domains.py`, `bdd/domain_distances.json`): cross-region pairs ResNet-18 MMD 0.054–0.29 with label TV 0.20–0.28; noise floor ≈ 0.02–0.03.
- **Inputs** (`vehicular/prepare_main.py`, `artifacts/vehicular/main_most/inputs`): 12,217 eligible cars, cohort 1,000 (keyed hash), 2,169 crossings; RSUs nominal 300 m (282) and sparse 600 m (93); contacts with TR 38.901 UMi model (`vehicular/radio.py`).
- **Runner** (`vehicular/main_run.py`): 8 configurations of plan §5; warm models via `--prepare-warm 1 2 3` (validation acc 0.81–0.94, **macro acc only 0.32–0.43**).
- **M4 engineering check:** block `cDay_rNight` seed 1, all 8 configs: 2,104/2,110 crossings evaluated; paired eligible counts identical; no NaN; transfer completion ideal 100 %, nominal 60 %/66 %, sparse 19 %/22 %; determinism verified. **Only counts were inspected — no effect sizes (keep it so until the freeze).**
- **Re-prepared with the calibrated radio (2026-10-03)**, Shannon-era inputs/runs kept in `artifacts/vehicular/main_most/_shannon_baseline/`:
  - Seeds 42 / 43 / 44 all prepared: eligible 12,217 / 12,225 / 12,215; cohort 1,000; crossings in cohort 2,169 / 2,133 / 2,147; RSUs 282 / 93. Seeds 43/44 `warm/` is a symlink to `main_most/warm` (warm models depend on BDD pools + training seed only).
  - Covered vehicle-seconds (seed 42): nominal 3.69 M → 2.95 M (−20 %), sparse 2.02 M → 1.25 M (−38 %).
  - M4 recheck, `cDay_rNight` seed 1, all 8 configs (4 in parallel on GPU 1, ~25 min): 2,104/2,110 evaluated everywhere; transfer completion up/down nominal 0.50/0.55 (was 0.60/0.66), sparse 0.17/0.18 (was 0.19/0.22), ideal 1.00. `local`, `full_ideal`, `unchanged_local` reproduce the baseline bit for bit (transitions and server hashes). **Counts only — no effect sizes inspected.** Script: `scratch/m4_mcs.sh`.
- Fixed during M4: GPU allocator fragmentation (expandable segments), stacked-view retention, CPU oversubscription (`FEDRAN_THREADS`, default 4).

## 5. Freeze decisions (author, 2026-10-03: "go with the recommendations")

1. Primary metric: **supported-class macro accuracy** — macro over classes with ≥ 15 examples in every val and test pool = {pedestrian, car, truck, traffic light, traffic sign} (classes 0, 2, 3, 8, 9). Plain macro is dominated by classes with 0–3 test examples; plain accuracy hides majority-class collapse.
2. Primary horizon **60 s**; 30 and 120 s secondary.
3. Warm-up and local learning tuned on validation pools only (readiness, below).
4. Severity analysis: block-level outcome (drift config − paired unchanged-distribution control) ~ ResNet MMD of the assignment, with destination-domain difficulty as covariate; replication = traffic seed × training seed. Exact formula goes into the frozen plan file (to write after readiness).
5. Training seeds: 3 provisional — final number from the readiness MDE (no outcome-dependent extensions).
6. Deterministic re-run accepted instead of save/resume.
Campaign cost correction: 648 runs ≈ 34 h on GPU 1 (4 parallel), not 13 h.

### 5.1 Readiness check (2026-10-03; `vehicular/readiness.py`, outputs `artifacts/vehicular/readiness/`)

Validation pools only; runs with `--eval-split val --run-tag readiness` (→ `runs_readiness/`); variance step prints only SDs, never means. Selection rules are declared in the module docstring.
- **Warm grid** (seed 101; steps 3k/6k/12k × lr 0.01/0.03/0.1 × sampler uniform/sqrt): selected **3000 steps, lr 0.03, sqrt sampler** (mean supported macro 0.727; range 0.64–0.73). Written to all three configs (`warmup.sampler` new; warm cache now keyed by hyperparameters).
- **Adaptation grid v1** (plain CE, lr 0.01–0.3): every setting *lost* 12–45 pp at 60 s → chain stopped before the runs.
- **Adaptation grid v2** (CE vs **logit-adjusted CE** with the pooled training prior, lr 0.001–0.1): lr ≥ 0.01 still destroys models (1 SGD step on 8 examples is too noisy); best = **logit_adjusted, lr 0.001**: +0.8 / +1.4 / +2.0 pp at 30 / 60 / 120 s (stream SD ≈ 1 pp) vs a mean domain gap of 7.3 pp. Gate (< 2 pp at 60 s) fired; **author decided to proceed** with these settings. Interpretation: at 8 labeled examples per 10 s, vehicles cannot adapt alone within a minute; model change comes from incorporation. Local-only configs will show near-zero change — report as a finding.
- **Design (metadata only):** corr(ResNet MMD, destination difficulty) = 0.11 (VIF 1.01); corr(MMD, label TV) = 0.17 → distance and difficulty are separable.
- **Variance runs:** 3 assignments (cDay_rDay 0.054, cNight_rNight 0.111, cDay_rNight 0.26) × traffic 42/43 × seeds 101–103 × {full_nominal, unchanged_full_nominal} = 36 runs, all OK (2026-10-03 17:17–19:16). Blinded result (SDs only): block-level training-seed SD 1.0–1.5 pp (drift − control); assignment × traffic SD estimated 0 (2 traffic seeds, fragile). Detectable effect across the MMD span with 3 / 5 / 8 seeds: arrival gap 1.41 / 1.09 / 0.86 pp, retention 1.07 / 0.83 / 0.65, adaptation 1.47 / 1.14 / 0.90 (+3 % with difficulty covariate). Paired process identical (5.84 local updates, 3.75 incorporations per vehicle by 60 s; 15 of ~2,070 crossings censored per block). → 3 training seeds recommended.
- **Frozen plan approved 2026-10-04** (`docs/protocols/main_freeze.md`), analysis `vehicular/freeze_analysis.py` (synthetic tests only; 74 tests pass). Committed **7391c7a** (local, not pushed). Config hashes in `configs/vehicular/FROZEN_SHA256`. Pre-freeze test-split runs moved to `artifacts/vehicular/main_most/_pre_freeze_runs_mcs`.

## 5.2 Main campaign (M5) — running since 2026-10-04 06:20

- Script `scratch/campaign.sh` (GPU 1, 4 parallel, nice 19; checks FROZEN_SHA256; skips runs whose manifest has `eval_split: test`, so re-launching resumes). Log `scratch/logs/campaign.log` (`ok` / `FAILED` per run), per-run logs `scratch/logs/campaign/`.
- Order: training seed 1 for all traffic seeds and assignments first, then seeds 2, 3. Expected ≈ 34 h.
- At the end it runs `vehicular.freeze_analysis` once → `artifacts/vehicular/main_analysis.json` (refuses if any run is missing/stale). Any FAILED run: re-launch the script (deterministic re-run), then the analysis runs.
- Check progress: `grep -c "^ok " scratch/logs/campaign.log` (648 expected), `grep FAILED scratch/logs/campaign.log`.
- Relaunch: `cd ~/ResearchFL/fedran && PY=~/miniconda3/envs/fedran/bin/python nohup bash scratch/campaign.sh > scratch/logs/campaign.log 2>&1 &` (the log is overwritten; finished runs are skipped).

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
  - **Adopted 2026-10-03** (`rate_model="mcs"`, `mac_overhead_s=3e-4`, RSU capacity 11 Mb/s); `prepare_main` and the M4 block counts re-run (see §4). Residual limits to report: deterministic LOS geometry only, single RSU, no shadowing; edge-of-coverage rates (600–700 m) remain the largest error.
- (done) add an `mcs` rate model to `radio.py` (rate = 802.11p MCS rate at received power x efficiency, range set by the −85 dBm sensitivity), fit efficiency on E1, check residual error on E2/E3, then decide with the author whether the main campaign adopts it (requires re-running `prepare_main` contacts before the freeze).
- (superseded) credit-based flow control in the transfer app (queue a fragment only when the MAC signals `sigSentPacket`, window W ~ 4, bounded queue as safety) so that latency is MAC/contention-limited; rerun the 17 cases; then fit the analytical rate mapping (eta, SNR floor or an 802.11p MCS-table rate, RSU capacity) and document the calibrated parameters and residual error.

## 8. Remote helpers (Windows scratchpad, recreate if lost)

- `gxf.sh FILE` — runs a local bash file on galactus in `~/ResearchFL/fedran` (sets `$PY`).
- `sync_to_galactus.sh PATH...` — tar-copies files from the local mirror `scratchpad/fedran_src` into the repo.
- PowerShell → WSL loses quotes: always put remote commands in a file.

## 5.3 Main campaign result (2026-10-05)

- Campaign finished 2026-10-05 15:29: 648/648 runs, 0 failed. Frozen analysis ran once → `artifacts/vehicular/main_analysis.json`. Figure `artifacts/vehicular/figures/fig_severity.{pdf,png}` (script `scratch/fig_severity.py`).
- **Primary: SUPPORTED.** Arrival gap (full_nominal − unchanged control, 60 s) grows by **10.1 pp over the MMD span** (95 % CI 5.5–14.6), β1 = 48.8 pp/MMD, t6 = 5.40, p = 0.0017; difficulty β2 = −3.4 (p = 0.88). Assignment values 1.26 (cNight_rNight) … 12.56 (cDay_rNight).
- Robustness: without difficulty 10.0 pp (p = 0.0006); Spearman ρ = 0.82 (p = 0.007); label TV instead of MMD p = 0.57 (does not predict); retention loss @60 +8.7 pp (p = 0.0005), adaptation @60 +8.7 pp (p = 0.0018); horizons 30/120 similar.
- **Asymmetry:** per direction each inconclusive (from city 10.6 pp, CI −2.7–23.9; from residential 9.4, CI −2.5–21.3). Leaving night → non-night costs 11–18 pp in all 4 assignments; entering night costs −2.2–2.0 pp in 3 of 4 (exception cDay→rNight 10.6).
- MMD values form two groups (0.05–0.11 vs 0.20–0.26, night × day/dusk); within the low group not monotone.
- Descriptive @60 s (arrival / retention / adaptation / incorporations): local 2.06 / −0.16 / 0.37 / 0; full ideal 5.83 / 5.63 / 4.08 / 5.88; full nominal 5.35 / 5.63 / 3.21 / 3.77; sparse 4.20 / 4.07 / 1.74 / 1.54; partial 4.33 / 5.26 / 0.55; partial+replay 4.30 / 5.83 / 0.00. Controls ≈ 0. Collaboration enlarges arrival gap (region-specific models) and recovers 60 % (nominal), 70 % (ideal), 41 % (sparse) within 60 s; replay did not reduce retention loss.
- Paper: new draft `Downloads/John_NextEvent/severity_draft.tex` (Windows PC) with results filled in; κ draft kept unchanged.

## 5.4 Extension: intermediate region differences (2026-10-05, running)

- Goal: test whether severity is graded below the night × day/dusk group (answers "is it just night?"). Protocol `docs/protocols/ext_weather_freeze.md` (part A fixed before distances; amendment A1 + part B fixed before runs; fingerprints `configs/vehicular/EXT_FROZEN_SHA256`). Not committed yet.
- Data finding (metadata only): BDD100K pair distances are bimodal — ≤ 0.13 or ≥ 0.20 — for weather-specific and highway domains too; night vs. not night dominates. The original rule picked only 2 pairs → A1 widened candidates (highway on the city side), bins [0.10, 0.16), max 3 uses/domain, plus all gap pairs [0.16, 0.20).
- Selected: x_city_day_clear__dusk 0.105, x_city_dusk_clear__day_clear 0.114, x_city_night_rainy__night 0.125, x_hwy_dusk__day_snowy 0.131, x_city_dusk_clear__day_snowy 0.149, x_city_dusk_clear__night 0.186.
- Pools `bdd/pools_ext/` (weather) and `bdd/pools_ext_hwy/` (highway + links to all), distances `bdd/domain_distances_ext{,_hwy}.json`, selection `bdd/ext_selection.json`, difficulty `bdd/ext_difficulty.json`, design `bdd/ext_design.json`.
- Primary: graded test over 11 assignments with MMD < 0.20 (5 main + 6 new), margin 1.8 pp. Power: ~60–65 % if main slope holds (realistic MDE 7.6 pp vs expected 6.4 pp) → non-significant = inconclusive.
- Runs: 108 (6 × 3 traffic × 3 seeds × {full_nominal, unchanged_full_nominal}), script `scratch/ext_campaign.sh`, log `scratch/logs/ext_campaign.log`, started 2026-10-05 18:45 on GPU 1, ~6 h. Auto-runs `vehicular.ext_analysis` → `artifacts/vehicular/ext_analysis.json`.

### 5.4.1 Extension result (2026-10-06 00:36; `artifacts/vehicular/ext_analysis.json`)

- 108/108 runs, 0 failed; analysis ran once.
- **Primary (graded, 11 assignments with MMD < 0.20): INCONCLUSIVE.** Effect over the 0.132 span −0.06 pp, 95 % CI −6.4 to 6.3, p = 0.98; Spearman ρ = 0.44 (p = 0.18). Difficulty β = 32.6 (p = 0.077). The CI upper bound (6.25) sits just below the main slope projected to this span (6.45).
- New assignment values (pp): day_clear/dusk 2.54, dusk_clear/day_clear 2.97, night_rainy/night 1.20, hwy_dusk/day_snowy 8.99, dusk_clear/day_snowy 4.72, dusk_clear/night 3.94.
- Out-of-sample: 6/6 inside the main model's 95 % prediction intervals (wide, ±6 pp); mean error −0.28 pp, mean |error| 1.93 pp.
- Combined 15 assignments: supported, 9.7 pp over full span (CI 5.3–14.0), p = 0.0004.
- Asymmetry replicated on new pairs: dusk_clear/night: from city (dusk → night) −0.97, from residential (night → dusk) 10.41; night/night pairs small.
- Reading: below the night group severity stays ~1–5 pp and does not track MMD detectably; the large effects come from leaving night for lit domains. Evidence fits a threshold/direction effect better than a smooth graded relation (exploratory interpretation).

## 5.5 Direction probe (exploratory, 2026-10-06) and paper figures

- Plan `docs/protocols/direction_probe.md` (written before running; fingerprint `scratch/direction_probe_plan_sha256.txt`), code `vehicular/direction_probe.py`, outputs `artifacts/vehicular/direction_probe/{models,campaign}.json`.
- P1 warm models (no collaboration, val pools, seeds 1–3, 12 domains): leaving night 19.8 pp vs entering night 9.9 pp (13 cross-region pairs each) → asymmetry exists before collaboration (task/data).
- P3 per-channel mean/std matching removes only 2 % (leaving) / 6 % (entering) of the gap → not global photometry.
- P2 per class: leaving night loses 40 pp on traffic lights vs 17–19 on car/truck/sign; entering night ≤ 15 pp any class (light 10, sign 2) → night models rely on lit-lamp appearance.
- P4 campaign by direction type: arrival gap leaving night local 7.4 → full nominal 15.2 (sparse 12.9); entering night arrival ≈ 0–2 but retention loss 10.5 (full nominal) → same mechanism seen as forgetting after adopting a night model.
- BDD100K Table 4 (detection) shows the opposite direction (day-trained −7.0 AP at night; non-day-trained +0.6 on day); explanation for the difference is a hypothesis (task/metric).
- Figures `vehicular/paper_figures.py` → `artifacts/vehicular/figures/`: fig_scenario, fig_time, fig_direction, fig_direction_campaign, fig_local_lr (+ fig_severity via scratch/fig_severity_ext.py). All in the draft.
- Not yet committed: direction_probe.{md,py}, paper_figures.py, this status section.

## 5.6 Post-review reanalyses (2026-10-06; post hoc, `vehicular/review_reanalysis.py`, outputs `artifacts/vehicular/review/`)

- R1 distance: ResNet-50 MMD 9.4 pp (CI 5.2–13.5, p 0.0015, rank agreement with ResNet-18 0.98); pooled-RGB MMD 9.7 pp (CI 0.3–19.0, p 0.045).
- R3 absolute accuracy (supported macro, %): local before/arrival/dest@60 = 70.1/68.0/68.4; full nominal 64.1/58.7/61.9; collaboration is −6.5 pp vs local at 60 s (CI −9.1 to −3.8), 0/9 assignments positive, for every collaborative config and horizon. **Collaboration (regional models) lowers absolute accuracy in our setup**; cause not isolated (suspected regional-model drift from accumulated logit-adjusted updates over 2 h).
- Severity relation also holds for local vehicles: 4.0 pp over MMD span (CI 1.4–6.5, p 0.009); collaboration amplifies (8–11 pp).
- R7 asymmetry (warm models, bootstrap): leaving 19.8 [17.7, 22.0], entering 9.9 [6.2, 13.6], diff 9.9 [5.6, 14.3]; traffic lights diff 29.8 [19.0, 39.8]; light share city night 20–22 % vs 13–16 % lit; in-domain light acc night 0.92–0.93.
- R8 robustness: leave-one-out 8.8–11.0 pp (max p 0.010); Theil–Sen 10.0 [3.7, 13.7]; mixed model (81 blocks, assignment RE, traffic FE, REML) 10.1 [5.5, 14.6], p 0.0017; variance assignment 4.0 vs residual 0.8.
- Draft revised for reviewer points 1–8: terminology "training-free", control specified (city-street domain; arrival gap 0 by construction), absolute-accuracy table, guidelines rewritten (verify collaboration benefit), "frozen and committed" instead of "pre-registered", reproducibility section, scope narrowed to crop classification.
- Open: diagnose why regional models underperform local ones (would need server-model snapshots).

## 5.7 Collaboration diagnosis (2026-10-06; validation pools only; `vehicular/collab_diagnosis.py`, outputs `artifacts/vehicular/collab_diag/`)

- Offline emulation (centralized large-batch SGD, 720 steps from each warm model): no degradation (S stable or up); logit adjustment raises predictions on unsupported classes 3 % → 12 %.
- Weight interpolation (1−t)·own + t·other, scored on own: separate init 0.69 → 0.59 (t 0.3) → 0.39 (t 0.5); shared init 0.70 → 0.70 → 0.68. **Campaign warm models are seeded per domain → regional models do not share an initialization.**
- Server snapshots every 30 rounds (`main_run --snapshot-every`, runs `runs_diag_*`, full_ideal, seed 1, cDay_rDay + cNight_rDay): servers degrade over 2 h for LA (0.73→0.59 / 0.62→0.51), CE (→0.59/0.43), LA lr 1e-4 (→0.62/0.51). Local servers unchanged.
- Remedy `warmup.init = "shared"` (new option in main_run; default per_domain unchanged, test added): absolute dest@60 collaborating vs local — cDay_rDay 72.1 vs 73.2 (was 60.1 vs 72.6); cNight_rDay 66.5 vs 62.4 (was 60.7 vs 62.1). Shared-init servers still drop 4–11 pp over 2 h from their shared warm start (city_day 0.753→0.698, res_day 0.712→0.676 / 0.600, city_night 0.744→0.699) → residual cross-region mixing by crossing vehicles. NB: in snapshots.json the round-0 entries of diag_la_shared runs use the per-domain warm models (mislabel); shared warm starts are the local-run end values.
- Mechanism: FedAvg of uploads where crossing vehicles upload models descended from the other region's server + different initializations.
- Diagnostic configs `configs/vehicular/diag_collab_{la,ce,la_lr1e-4,la_shared}.json`.
- Paper updated (diagnosis paragraph, discussion, limitation, abstract, conclusion). Option on the table: corrected confirmatory replication with shared init (primary + control + local, ~243 runs, ~15 h).

## 5.8 Corrected replication and mitigation results (2026-10-07)

- **Replication** (shared init, 243 runs, frozen + pushed 4cfaa97 before runs; `artifacts/vehicular/replication_analysis.json`): primary **SUPPORTED** — 7.0 pp over MMD span (95 % CI 3.4–10.5), p = 0.003, β1 = 33.8; difficulty p = 0.82; without difficulty 7.0 [3.8, 10.2]; Spearman 0.78 (p 0.013); per direction inconclusive; local vehicles 4.1 [1.1, 7.2] p 0.016. Values 2.0 pp lower than original (CI 1.0–3.0) → defect inflated severity, didn't create it.
- Collaboration now beneficial: full − local absolute = source before +1.2 [0.4, 1.9], arrival 0.0, dest@30 +2.2 [0.5, 3.9] (9/9), @60 +1.9 [0.3, 3.5] (8/9), @120 +1.3 [0.1, 2.6]. Relative @60: full gap 3.33 / retention 2.89 / adaptation 2.27; local 2.16 / −0.16 / 0.40.
- Direction (replication): leaving night arrival local 8.4, full 11.4; entering night full retention 6.0 (`direction_probe/campaign_replication.json`).
- **Mitigation** (traffic 42, 108 runs, frozen + pushed 4006c37 before runs; `mitigation_analysis.json`), dest@60 vs full: cache +0.4 [0.0, 0.8] **improves** (+0.9 at 30 s, +0.9 source before); severity-aware +0.5 [−0.2, 1.1] no clear diff (+0.4 vs partial); partial 0.0; provenance −0.9 [−2.3, 0.6] (arrival 64.2 vs 67.8 → crossing vehicles' uploads help the other region's model).
- Novelty check: caching ≈ known multi-model family (FedDrift, clustered FL e.g. Fielding, FedRAV — arXiv 2411.13979, closest neighbour: region models for AV traffic object classification, partitions by data distance; method paper). Framed as testing known strategy families.
- Paper fully revised 2026-10-07 (headline = replication; collaboration and mitigation sections; FedRAV in related work/table). Backup severity_draft.backup-2026-10-07.tex.

## 5.9 Impact characterization (2026-10-07; exploratory, post hoc; `vehicular/impact_analysis.py`, `vehicular/impact_figures.py`)
- Per-crossing view of the shared-init replication (drift, control and local runs paired crossing by crossing). Output `artifacts/vehicular/impact/impact_analysis.json`; figures fig_anatomy, fig_gap_distribution, fig_duration, fig_class_gap in `artifacts/vehicular/figures/` (PT versions in `figures_pt/`).
- Day vs night pairs, collaborating: arrival gap 7.7 pp (11 % relative), 44 % [37, 51] of crossings > 10 pp, 3 % > 20 pp, worst decile 19.7; leaving night 11.6 pp, 69 % > 10 pp. Local: 4.9 pp mean but bimodal, 56 % > 10 pp, 29 % > 20 pp. Same lighting: 0.8 pp, none > 10; adjacent 3.1 pp, 15 % > 10.
- Recovery (still in destination): collab closes 87 % of the gap by 30 s, 99 % by 120 s; degraded share 44 → 10 → 6 %. Local closes 6 % / 20 %; 57 % stay degraded. Degraded seconds per crossing in first 120 s: 12 vs 50.
- Forgetting: collab loses 7.8 pp on the source within 60 s; local ~0. 68 % of crossings are returns (day-night return gap 6.1 vs first entry 11.0). Stays: median 130 s, 16 % < 30 s, 47 % < 120 s.
- Fleet: 4.7 % of cohort time is within 120 s after a crossing; degraded (>10 pp, lower bound, linear interpolation) 0.6 % collab vs 2.7 % local in day-night assignments.
- Classes (collab): night→day traffic light 27, sign 19, car 11 pp; day→night car 12, truck 12, pedestrian 9, but light −8 and sign −10 (macro 2.8 hides it).
- Draft restructured: impact first (sec:cost, sec:duration, sec:who), then frozen test (sec:test); fig_direction_campaign dropped. Deck v7: slides custo, duracao, quem; res3 removed.
- Mitigation in the impact view (`python -m vehicular.impact_analysis --mitigation`, output `artifacts/vehicular/impact/impact_mitigation.json`, figure fig_mitigation_impact; traffic 42, exploratory). Absolute destination accuracy at 60 s vs full: same lighting cache 0.0, severity +0.3, partial +0.3, provenance −1.9 [−3.1, −0.7]; day-night cache +2.2 [1.6, 2.7], severity +1.9 [1.3, 2.5], provenance +2.8 [0.9, 4.7], partial −1.3. Specializing strategies arrive lower (55.8–59.2 vs 62.1 %) but recover higher; forgetting 12.8 (cache) / 17.0 (provenance) vs 7.7 pp; cache on day-night returns +3.1 pp at 30 s. Gaps relative to own pre-crossing accuracy are not comparable across strategies (they change it), hence absolute / common-reference metrics.

## 6. Thesis alignment and work 3 (2026-10-08)

Thesis (qualificação already defended): FedAlert (RQ1, ISCC 2026) · ALFadapt (RQ2, SBRC 2025; author considers it weak, to be demoted to a preliminary study) · V2V divided-fleet detector (Ch. 6, manuscript) · VEDRA = this severity study (RQ3: what governs severity under mobility). Gap: the title promises "mobility-aware hierarchical adaptation" and nothing delivers it → **work 3 (next, author decision): anticipatory, severity-aware adaptation to mobility-induced drift** — anticipate (prefetch destination region model before crossing), reuse (restore stored region model on returns, 68 % of crossings), label-free adaptation on first visits (model uses GroupNorm → TENT/SAR-style affine adaptation, not BN stats), strength gated by predicted region distance (incl. asymmetry). Rewording RQ2 needs advisor agreement. Then work 4 (V2V detector on VEDRA traces) and RQ4 integration. Optional: SHIFT dataset (CVPR 2022) for a controlled graded-severity extension of VEDRA (check its label set first — traffic lights?).

### 6.1 Step 0 — headroom check (go/no-go)
- Plan `docs/protocols/headroom_check.md` (written before runs), code `main_run --diag-candidates` + `vehicular/headroom_analysis.py`, test `tests/test_vehicular_headroom.py`. Identity check passed (`scratch/headroom_identity.sh`). Committed + pushed **3dd51e4** before the runs.
- Runs: full_nominal, traffic 42, 9 assignments × seeds 1–3, **validation pools** (`runs_headroom/`), GPU 1, script `scratch/headroom.sh`, log `scratch/logs/headroom.log`; started 2026-10-08 12:27; auto-runs the analysis → `artifacts/vehicular/headroom/headroom_analysis.json` (prints GATE).
- Gate (day–night assignments, mean of 0/30/60 s): GO if H(R_ant) ≥ 2 pp and anticipation adds ≥ 1 pp over cache; GREY 1–2 pp; NO-GO < 1 pp → pivot to work 4.

### 6.2 Headroom result (2026-10-08 14:11; `artifacts/vehicular/headroom/headroom_analysis.json`)
- 27/27 runs ok; analysis ran once. **GATE: GREY** — day–night H(R_ant) = 2.36 pp [1.03, 3.70] (≥ 2) but anticipation over cache = 0.92 [0.30, 1.54] (< 1). R_cache 1.44, best 2.90.
- Headroom is almost entirely the **first round after a crossing**: day–night R_ant 6.5 pp at 0 s, 0.6 at 30 s, 0.0 at 60 s, −0.3 at 120 s; full collaboration already takes in the server model within ~10–30 s. Same light ≈ 0, adjacent ≈ 0.6 (wide CIs).
- Post hoc (not in the gate): **always prefetching the destination server model dominates caching, even on returns** — day–night server 2.65 vs R_cache 1.44 (returns: 2.56 vs 2.13; cache negative at 60/120 s, stale). Best ≈ server + 0.25 → selection adds little. Arrival levels e.g. cDay_rNight own 60.8 vs server 70.0; cNight_rDay 60.1 vs 68.4.
- Oracle assumes the download completes before the crossing (ideal timing, no feedback on servers).
- Per protocol, GREY → label-free probe needed before proceeding. Open: realistic prefetch feasibility with calibrated links (contacts before the crossing).

### 6.3 Decision after headroom (2026-10-09)
- Author + Claude: do **not** build a mitigation method for location-induced drift (little room, simple prefetch wins, crowded literature). Pivot to **drift discrimination: which drifts deserve adaptation** under realistic mobility. Draft plan `docs/protocols/work3_drift_discrimination_plan.md` (lit table, H1–H3, detectors D1–D7 incl. location-conditioned V2V statistic, gates). Open decisions listed in its §7. FedAlert / Ch. 6 V2V detector code is not on galactus (ask author).

### 6.4 Work 3 P0 started (2026-10-09) — and a VEDRA modelling issue found
- Author: advisors agree with the reframing; FedAlert code = github.com/Twinte/FedAlert (client: grad-norm Z-score 1.8 + CUSUM on loss δ 0.05 h 5 vs calibrated baseline; server: critical mass 10 %, L2 divergence > 0.002 on ≤ 3 alerted clients, 15-round trimmed-mean recovery, 10-round cooldown).
- V2V link model chosen (Claude, author delegated): 3GPP TR 37.885 Urban V2V (ns-3 constants), 5.9 GHz, 23 dBm, −85 dBm sensitivity, same street (OSM way id before '#') → LOS/NLOSv with P_LOS = min(1, 1.05 e^−0.0114d), other streets → NLOS. Median reach ≈ 77 m NLOS, ≈ 580 m NLOSv. `vehicular/v2v.py` (fedran_dev, uncommitted) → `inputs/contacts_v2v.parquet` (seed 42: 2.88 M contacts, ~4,000/round, 539 cohort vehicles present per round).
- **Finding:** 81 % of V2V contacts are < 5 m apart: parked cars stacked in parking areas (speed 0, same lane). **85 % of cohort vehicle-seconds are parked (stopped ≥ 10 min)**; 666/1000 cohort cars park ≥ 60 s. VEDRA's schedule gives observations to every present vehicle regardless of speed, so parked cars keep "observing", training, uploading and using RSU capacity. Crossings themselves are by moving cars; impact exposure shares (4.7 % of cohort time within 120 s of a crossing, 0.6 % degraded) use all cohort time as denominator → for driving time they would be ~6–7× larger. Needs an author decision before continuing (see chat 2026-10-09).
- 2026-10-09: work 3 moved to its own checkout `~/ResearchFL/fedran_work3` (branch `work3`, outputs `artifacts/work3/`); its status is `docs/STATUS_work3.md` there (local copy: Projetos/work3_drift_discrimination/STATUS_work3.md). Parking check running there.
- **2026-10-09 parking check (work 3 checkout, validation pools, exploratory; `fedran_work3/artifacts/work3/parkcheck/parkcheck_analysis.json`): MATERIAL.**
  - Severity relation still supported but smaller: 7.7 → 4.2 pp over the MMD span (p 0.0004).
  - Day–night arrival gaps 5.6–8.9 → 2.4–5.0 pp.
  - Forgetting 5.5 → 1.5 pp; share of drop closed by 30 s 89 % → 61 %.
  - Collaboration benefit 2.6 → 3.7 pp; upload completion 50 → 94 %; headroom GREY → NO-GO.
  - **VEDRA's paper numbers depend on parked cars learning: a corrected confirmatory campaign (frozen, test pools) is recommended before publication.** Details: fedran_work3/docs/STATUS_work3.md.

## 7. Corrected campaign — parked cars switched off (2026-10-10)
- Author approved. Protocol `docs/protocols/vedra_corrected_freeze.md` frozen and pushed (**43aa145**) before any test run. `main` was fast-forwarded to `work3` (work-3 keys off by default).
- **Configs:** `configs/vehicular/main_most{,_traffic43,_traffic44}_corrected.json` + `main_most_corrected_park300.json`; hashes in `CORRECTED_FROZEN_SHA256`. Outputs in `artifacts/vehicular/main_most*_corrected*/`.
- **Pre-freeze checks:** parked share 85.4–85.6 % (300 s rule 85.3 %); identity without parking = shared replication; smoke upload completion 0.94; tests 84 pass.
- **Runs:** 243 primary + 54 sensitivity, GPU 1, 4 parallel. Started 2026-10-10 19:03. Script `scratch/corrected.sh`, log `scratch/logs/corrected.log`; the analysis runs automatically → `artifacts/vehicular/corrected_analysis.json`.
- **Check progress:** `grep -c "^ok " scratch/logs/corrected.log` (297 expected).

### 7.1 Corrected campaign RESULT (2026-10-11 03:16; `artifacts/vehicular/corrected_analysis.json`)
- 297/297 runs ok, 0 failed; the analysis ran once.
- **Primary: SUPPORTED, 3.7 pp over the MMD span [0.9, 6.5], p = 0.017** (replication 7.0 [3.4, 10.5], p 0.003).
  - Assignment values change by −1.45 pp on average vs the replication [−2.5, −0.4].
  - Day–night pairs ≈ 4.1–4.4 pp (were 6.2–7.9).
  - Without difficulty: 3.75 [1.2, 6.3], p 0.010. Spearman 0.58 (p 0.10). Per direction inconclusive.
- **Local vehicles:** 4.1 pp [1.1, 7.2], p 0.016, identical to the replication → collaborating vehicles are no longer more severe than local ones. "Collaboration amplifies severity" does not hold in the corrected setup.
- **Collaboration benefit (full − local, absolute), 9/9 assignments positive at every time:** before +2.2, arrival +2.5, 30 s +3.2, 60 s +3.0 [1.8, 4.1], 120 s +2.7 pp (replication: arrival 0.0, 60 s +1.9).
- **Parking-threshold sensitivity (traffic 42):** 60 s 3.70 vs 300 s 3.71 pp → robust.
- **Process:** trained 56 k vs parked 332 k vehicle-rounds per run; uploads 94 % complete.
- **Impact (descriptive; to examine before quoting):**
  - Day–night per-crossing mean arrival gap 4.2 pp, but 56 % of crossings > 10 pp at arrival (p90 19 pp). The distribution looks bimodal by direction — check.
  - Same light ~0; adjacent 1.8 pp, 17 % > 10 pp.
  - Exposure on **driving time:** 33 % of driving time is within 120 s after a crossing; degraded (> 10 pp) 15.6 % of driving time in day–night assignments (local 18.5 %). On all cohort time: 2.2 %.
- **Direction check (2026-10-11; descriptive, per crossing, strict day↔night = cDay_rNight + cNight_rDay; raw gap = source before − destination arrival).** The 56 % > 10 pp figure is correct: the corrected collaborating distribution is bimodal, not uniformly smaller.

  | Corrected, collaborating | Mean | Median | > 10 pp | < −10 pp (gain) |
  |---|---|---|---|---|
  | All | 4.2 | 12.5 | 56 % | 25 % |
  | Leaving night | 7.5 | — | 58 % (> 20: 17 %) | 10 % |
  | Entering night | 0.9 | — | 55 % | 41 % |

  - Replication collaborating was near-unimodal: mean 7.7, 44 % > 10, 4 % < −10. Local vehicles (both setups, identical) are bimodal: 56 % > 10, 35 % < −10.
  - **Explained by returns:**

    | Crossing type | Share | Corrected | Replication |
    |---|---|---|---|
    | First entry | 32 % | mean 10.5 pp, 78 % > 10, 11 % gains | mean 11.0, 57 % > 10 |
    | Return | 68 % | mean 1.2, 46 % > 10, 32 % gains | — |
    | Return after a source stay < 300 s | — | mean ≈ 0–1, a third gain > 10 pp | — |

  - Reading: the average shrinks because short-stay returns often go back to a region the model still fits (big gains). First entries cost more than in the replication.
  - Paper: report first entries vs returns, not only the mean. These raw gaps include domain-difficulty differences; inference stays on the control-adjusted primary.
- **2026-10-11 paper revision:**
  - `vedra_article.tex` revised to the corrected campaign; backup `vedra_article.backup-2026-10-11.tex`.
  - Figures regenerated in `artifacts/vehicular/figures_corrected/` (`impact_figures --corrected`, `paper_figures --only severity_corrected`). Copied to the paper folder; old figures kept in `figures_before_parking_correction/`.
  - Post hoc numbers: `vehicular/corrected_numbers.py` → `artifacts/vehicular/corrected_numbers.json`.
    - LOO 3.3–4.3 pp; p 0.065 / 0.071 without cDay_rNight / cNight_rDay.
    - Theil–Sen 3.8 [−0.5, 5.7]; ResNet-50 3.5 [1.0, 6.0], p 0.014; pooled RGB inconclusive; label TV p 0.83.
  - Mitigation, extension and direction-campaign sections are labelled as run before the parking correction. Mitigation rerun in the corrected setup is pending an author decision.
- **2026-10-11 corrected mitigation study:** protocol `docs/protocols/mitigation_corrected_freeze.md` frozen and pushed before runs. Config `main_most_corrected_mitig.json`; hashes in `MITIGATION_CORRECTED_FROZEN_SHA256`. 108 runs launched; log `scratch/logs/mitigation_corrected.log`; the analysis runs automatically → `artifacts/vehicular/mitigation_corrected_analysis.json` + `artifacts/vehicular/impact/impact_mitigation_corrected.json`.
- **Corrected mitigation RESULT (2026-10-11 10:17; `artifacts/vehicular/mitigation_corrected_analysis.json`):** 108/108 runs ok.

  | Strategy | dest_60 vs full | Verdict | Original verdict |
  |---|---|---|---|
  | B severity-aware | +0.33 [0.06, 0.60], 9/9 | **improves** | no clear diff. |
  | C cache | −0.03 [−0.20, 0.14] | no clear diff. | improves |
  | Partial | +0.02 | no clear diff. | no clear diff. |
  | A provenance | −2.11 [−4.51, 0.29]; arrival 63.8 vs 70.3 | no clear diff. | no clear diff. |

  - Per crossing, day–night vs full at 60 s: A +3.9 [0.2, 7.5], B +1.1, C +0.6, partial −0.2; same lighting A −3.6 [−4.9, −2.3].
  - The provenance reversal and the specialization trade-off are reproduced; forgetting with A is 12–21 pp.
  - Paper mitigation section, table, fig_time, fig_mitigation_impact, guidelines 3–4, lessons, limitations and conclusion updated (figures via `impact_figures --corrected`, `paper_figures --only absolute_time_corrected`; commit e4960d9).
- **2026-10-11 provenance clarification** (author question):
  - Frozen dest_60 counts all uncensored crossings, including vehicles that have already left. The per-crossing panel counts only vehicles still in the destination (~71 %).
  - Provenance per assignment, all crossings: −5.5 … +4.4 pp, SD 3.1, 7/9 negative → wide CI.
  - Vehicles that left before 60 s lose in all 9 assignments (−1.0 … −8.3 pp).
  - The day–night gain is mostly cNight_rDay: +6.7 for vehicles that stayed, +4.4 over all crossings. cDay_rNight: +1.0 stayed, −1.7 all.
  - Paper caption, mitigation paragraphs, lesson, guideline 3 and conclusion qualified accordingly; `vedra_overleaf.zip` rebuilt.

## 8. SHIFT study — step 0 (2026-10-13; exploratory, outcome-free)

- Motivation: colleague review of the VEDRA draft (`Downloads/sugestoes_revisao_artigo_VEDRA.txt` on the PC) — BDD100K pairs are bimodal (night vs lit), so a graded MMD–severity test needs controlled domains. Author chose SHIFT (CVPR 2022).
- **Data:** official server dl.cv.ethz.ch is gone (NXDOMAIN; shift-dev issues #78–#80). Unofficial HF mirror `KevinConnorLee/SHIFT` (discrete, front, 10 fps, train+val; no continuous set). Downloaded to `~/data/shift_hf` (91 GB: img.tar, semseg.tar, det_2d.json, seq.csv). Script `scratch/shift_download.sh`, log `scratch/logs/shift_download.log`. Sizes match the mirror listing.
- **Format:** one mp4 per sequence (img: mpeg4; semseg: h264 yuv444p), 500 annotated frames at 10 Hz (+1 trailing video frame). Per-frame metadata: timeofday_fine (6), weather_fine (9), town (8), sun altitude, cloudiness, precipitation, fog density. Decoder PyAV in a separate venv `~/venvs/shiftprep` (fedran env untouched).
- **Semseg caveat:** ids were RGB→YUV converted before encoding → neighbouring ids merge irrecoverably (pedestrian/pole 4, traffic light/static 19, traffic sign/wall 11, building/unlabeled 0). Vehicle 10, vegetation 9, road 7, sky 13 clean. ⇒ **no traffic-light/sign crops** (the BDD asymmetry mechanism cannot be tested on SHIFT); classes = 6 box classes.
- **Boxes include hidden objects** (simulator boxes). Visibility = share of own-class semseg pixels in the box; 2.2 % of boxes < 0.2 (filter). Pedestrian visibility counts poles too.
- **Code (uncommitted):** `vehicular/shift.py` (index → crop bank, stride 10 = 1 fps, ≥ 8 px, BDD crop geometry, splits as BDD: official train → train/val by keyed hash 10 %, official val → test), `vehicular/shift_step0.py` (availability + ResNet-18 MMD as `domains.py`, per-track cap 3, visibility ≥ 0.2, 3,000-crop sample). Chain `scratch/shift_step0_chain.sh`, outputs `artifacts/shift/step0/` (crop_index.parquet 1.18 M crops, crop_bank.npy, step0.json/.txt).
- **Result:** sequences 2,676 train / 324 val / 500 test. Fine cells (6 tod × 9 weather) 1.1k–13k train crops; coarse cells (tod × {fair, overcast, rain, fog}) 1.8k–33k; test pools small (146–5,089; overcast cells at sunrise/morning have 3–4 test sequences and empty classes).
  - MMD fine pairs 0.025–0.468, **continuous**; 257/1431 in [0.10, 0.20) (BDD: 2/103 in [0.14, 0.20)); coarse 53/276.
  - **Weather ladder at noon is monotone and graded:** slight cloudy 0.036, partial 0.053, small rain 0.106, mid rain 0.119, overcast 0.141, heavy rain 0.198, small fog 0.251, heavy fog 0.413.
  - **Time-of-day saturates:** morning/afternoon 0.10, dawn/dusk 0.22, sunrise/sunset 0.39 ≈ night 0.39 ≈ dark night 0.40 (sunrise/sunset as far as night).
  - Noise: random split-half 0.019–0.038 (BDD 0.02–0.03); sequence-disjoint 0.028–0.086 (median 0.05). Towns at benign daylight differ 0.07–0.17 (median 0.11); towns balanced across time of day.
  - Label TV between fine cells 0.008–0.244 (median 0.056), uncorrelated with MMD (r = 0.00) → appearance shift isolated from label shift.
- Verdict (author to confirm): GO on coverage. Open design choices for step 1: domain granularity (weather ladder as primary graded factor?), test-split size (re-split for larger test pools?), per-track cap, town as the "scene/region" factor, and whether this goes into the VEDRA paper or a new one.

### 8.1 SHIFT campaign prepared, NOT frozen (2026-10-13)
- Author decisions: weather as primary graded factor; re-split by sequence; towns as place factor; the paper reports BDD100K and SHIFT side by side. Plan `docs/protocols/shift_freeze.md` (draft).
- Pools `configs/vehicular/shift_pools.json` → `artifacts/shift/pools/` (daylight; built-up towns 02/03/05/10HD → city street, open 01/04/06/07 → residential; levels fair/overcast/rain/hrain/fog/hfog; re-split 60/20/20; cap 3/track; vis ≥ 0.2). All 6 classes ≥ 16 in every val/test pool.
- Configs `configs/vehicular/shift_most{,_traffic43,_traffic44}.json` (corrected setup + SHIFT pools, 36 assignments, horizons 10–600 s); dirs `artifacts/vehicular/shift_most*` link to the BDD inputs. Distances `shift_most/bdd/domain_distances.json`: MMD 0.061–0.471, 16/36 in [0.10, 0.20).
- Code (uncommitted): `vehicular/shift.py`, `shift_step0.py`, `shift_pools.py`, `shift_analysis.py` (+ `tests/test_vehicular_shift_analysis.py`, 5 pass), `scratch/shift_campaign.sh` (972 runs, ~37 h, auto-analysis).
- Readiness (`artifacts/shift/readiness/`): adapt-grid reselects logit-adjusted lr 0.001 (+2.25 of 9.0 pp at 60 s); in-domain warm macro 0.37–0.68; design r(MMD, difficulty) 0.38; variance SD 0.64 pp, MDE 0.45 pp (3 seeds) → 3 seeds; margin 3.0 pp (BDD slope margin × SHIFT span); identity of extra horizons OK; metadata.json computed; smokes OK on 42/43/44.
- **OPEN — author decision:** warm-up grid on SHIFT selects lr 0.1 (0.561) vs BDD lr 0.03 (0.547, gap 1.4 pp > 0.005 tie rule). A = keep BDD setting; B (recommended) = adopt lr 0.1, then redo adapt-grid, design and metadata (~20 min), not the variance runs. Author is waiting for the server to be free (other users) before deciding/launching.

### 8.2 SHIFT campaign FROZEN and LAUNCHED (2026-10-14)
- Author decisions 2026-10-14: warm-up lr 0.1 (B) and local lr 0.003 (B1), both selected on SHIFT validation by the BDD procedure (adapt-grid with lr-0.1 warm models picked 0.003: +1.72 vs +1.12 pp). Readiness files with the BDD warm-up kept in `artifacts/shift/readiness/warm_lr0.03/`. Variance runs not repeated (declared in the plan).
- Frozen commit **f7d2758** pushed to GitHub branch **`shift-campaign`** (not `main`: origin/main had the work-3 PR merge a2bf5ed with main_run changes; the campaign runs on the tested code = 66effcf + SHIFT files). Merge into main after the campaign.
- Margin 3.0 pp; hashes `configs/vehicular/SHIFT_FROZEN_SHA256` (all OK at launch).
- 972 runs launched 2026-10-14 11:14 on GPU 1 (4 parallel), `scratch/shift_campaign.sh`, log `scratch/logs/shift_campaign.log`, per-run logs `scratch/logs/shift_campaign/`; auto-analysis → `artifacts/vehicular/shift_analysis.json`. Expected ~37 h. Poll: Projetos/fedran_helpers/poll_shift.sh via gxf.sh.

## 9. Analytical model of crossing drift (2026-10-14; exploratory, post hoc)
- Colleague asked for a "mathematical proof"; author asked for an analytical section. Draft (PC): `Downloads/John_NextEvent/analytical_section.tex` (+ `analytical_refs.bib`, `fig_analytic.pdf`), not yet \input in vedra_article.tex. Remark 1 (class-averaged metric ⇒ pure label shift gives G = 0), Prop 1 (|G| ≤ B·class-conditional MMD; standard RKHS step), Prop 2 (symmetric predictors miss one direction by ≥ half the direction difference), Prop 3 (incorporation contracts exactly toward the regional model; floors G∞, L∞; Poisson ⇒ e^(−αλq t); cumulative deficit), Remark 2 (shared init ↔ linear mode connectivity).
- Checks `vehicular/analytic_checks.py` → `artifacts/vehicular/analytic_checks.json`; figure `vehicular/analytic_figures.py` → `artifacts/vehicular/figures_analytic/`. Diagnostic runs with `--diag-candidates` (corrected config, val pools, traffic 42, seed 1, full_nominal, 9 assignments) in `main_most_corrected/runs_theory/`.
  - C1: max |G| per MMD band 5.3 / 7.9 / 18.9 pp (<0.09 / 0.09–0.12 / 0.20–0.30); Spearman |G| vs class MMD 0.46 (p .05, 18 dependent cells); warm models 132 pairs ρ 0.68; max ratio 87 (crossings) vs 119 (warm).
  - C2: class-conditional vs marginal MMD r 0.99 (BDD), 0.98 (SHIFT).
  - P2: warm direction difference mean 7.7, max 20.7 pp → ≥ 3.8 pp.
  - C3 (server floors, still in destination, 60 s): ≥1 incorporation (13,059): gap 0.62 vs floor 0.60, retention 0.79 vs 0.77, MAE 0.44 / 0.39 pp; none (198): gap stays at arrival (r 0.998). Campaign 30 s: 0.3 % vs 56 % recovered. Warm models as floor proxies FAIL (forgetting 9.5 predicted vs 0.6 observed) → corrected regional models are generalists.
  - C4 (partial α 0.3 vs full, mitigation corrected, traffic 42): fitted α 0.27 [0.26, 0.27] @30 s, 0.25 @60 s, 0.18 @120 s (floors diverge between configs).
- **INTERIM LOOK (author request, 2026-10-15 09:30, 640/972 runs; 213 complete blocks, 5–6 of 9 per assignment; nothing changed; frozen verdict remains the final one):** primary FE 5.66 pp [4.42, 6.91], p < 1e-4 (supported); local 5.85; BDD-comparable OLS 3.71 [0.48, 6.94]; graded below 0.20 (21 assignments) 1.92 pp [0.27, 3.56], Spearman 0.48; LODO R² all ≤ 0.22 (MMD −0.62); collaboration +3.0 pp @60 s, 36/36. Strong asymmetry by which region is foggy: (city fair, res hfog) 8.5 pp vs (city hfog, res fair) 0.05. Output `artifacts/vehicular/shift_interim_640.json`.

### 8.3 SHIFT campaign RESULT (2026-10-16 01:06; `artifacts/vehicular/shift_analysis.json`; 972/972 ok, analysis ran once)
- **Primary (FE model): SUPPORTED, 5.81 pp over the MMD span [4.79, 6.82], p = 1.7e-11** (β = 14.2 pp per MMD unit; BDD corrected 17.9). Local vehicles 6.15 [5.29, 7.00].
- BDD-comparable OLS (MMD + difficulty) 3.65 [0.50, 6.80], p .024; Spearman 0.33 (p .048); local OLS 4.16.
- **Graded below 0.20 (21 assignments): borderline** — MMD + difficulty 1.67 [−0.02, 3.36], p .053; MMD only 1.84 [0.17, 3.50], p .032; Spearman 0.33 (p .14). (Interim at 640 runs had p .025.)
- **Out of sample (LODO): no training-free predictor works** — R² MMD −0.57, MMD reverse 0.20, pooled RGB 0.24, label TV −0.03, transfer −0.12, difficulty −0.12.
- FE with other predictors: transfer 5.18 pp (p < .001), pooled RGB 4.09 (p < .001), label TV n.s.
- Retention loss and adaptation also grow with MMD (60 s: 2.41 / 2.61 pp over span). Cumulative deficit (≤ 600 s) 10.7 pp over span [6.9, 14.6]; first entries 12.4.
- Collaboration: +3.0 pp at 60 s [2.4, 3.6], 35/36 assignments; +2.4 before, +2.6 on arrival (56.4 vs 53.4 %). Transfers 94 % complete.
- Asymmetry by which region is foggy persists: (city fair, res hfog) 7.97 vs (city hfog, res fair) 0.14 pp; city-street region holds 77 % of driving time.

## 10. Prop. 3 on SHIFT and paper streamlining (2026-10-16)
- Time course (campaign, test pools, 676k crossings; `analytic_checks.json` key SHIFT_P3_timecourse): counting artefact found — a download started in the source region can complete in the crossing round and is logged after the crossing (source model; 83 % by 10 s, 3.6 % recovery) → destination incorporations = N(h) − N(10 s). BDD α fit (0.25–0.27) is biased low by this (BDD has no 10 s horizon). Corrected: no destination incorporation → ~2 % recovered (30–600 s); ≥1 → 68 / 72 / 79 / 90 % at 30 / 60 / 120 / 300 s (floor moves). Rate 0.085/s (τ 11.7 s); NOT Poisson (regular ~1/round + uncovered share 5 % at 30 s → 19 % at 600 s). Transient over first 60 s, floor removed: slope 1.01, r 0.996 over 72 cells.
- Diagnostic runs (val, traffic 42, seed 1, 36 assignments × {full, partial α 0.3}, `--diag-candidates`, tag theory) launched 05:59, `scratch/shift_theory_diag.sh`, log `scratch/logs/shift_theory_diag.log`; the floor/α analysis runs via `analytic_checks --shift floors`.
- Streamlining plan agreed in principle (author to give the signal after the diagnostic results): one message (bounded severity / carried model / recovery to the regional model's floor), ~12 pages; evidence = final BDD + SHIFT campaigns; campaign history, extension, mitigation, direction probes, local-lr tuning, proofs → appendix/supplement; new file vedra_article_v2.tex (old one untouched). Open: venue page limit, supplementary allowed, mitigation to supplement.
- **Diagnostic runs DONE (72/72) → floors and α on SHIFT** (`analytic_checks.json` key SHIFT_P3_floors; destination incorporations counted after 10 s):
  - Floors (full incorporation, still in destination): ≥1 destination incorporation — gap 0.28 / 0.22 / 0.11 / −0.07 pp vs server floor 0.23 / 0.25 / 0.12 / −0.10 at 30 / 60 / 120 / 300 s (MAE ≈ 0.6 pp); retention 1.18 / 1.16 / 1.10 / 1.08 vs 1.20 / 1.11 / 1.04 / 0.91. None (≈3,000): gap stays at arrival (4.30 vs 4.41), retention ≈ 0. ⇒ vehicle tracks its destination server; the floor itself falls during the stay (server improves) → explains recovery rising 68 → 90 %.
  - α, partial (0.3) vs full run as floor: 0.28 / 0.24 / 0.16 (invalid comparison: different regional models). **α against the partial run's own server (correct):** 0.35 [0.35, 0.35] @30 s, 0.38 @60 s, 0.46 @120 s; grouped ratios ≈ 0.52 / 0.33 / 0.19 for N = 1 / 2 / 3 (0.7^N = 0.70 / 0.49 / 0.34); N = 0 ratio ≈ 1.0. ⇒ geometric decay holds, faster than the parameter contraction: accuracy is not linear along the segment; consistent with Prop. 3 as an upper bound (excess ≤ MΔ(1−α)^N). BDD α 0.25–0.27 was biased by both the counting artefact and the floor mismatch → replace fig_analytic (c) with the SHIFT own-server version.
