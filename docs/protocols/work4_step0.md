# Work 4 step 0 — signal and gap decomposition (offline, P4 logs)

Status: **FROZEN 2026-10-20 before the analysis touched the P4 logs** (author: "Let's start step 0"). Committed and pushed on branch `work4` before the single run. Project draft: `PROJECT_work4.md` (local folder `work4_propagated_drift/`), §4 step 0.

## Question
Does a real drift that travels with vehicles leave a label-free signal in the regions it reaches, early enough to matter? Concretely: in the work 3 P4 runs, does any label-free proxy alarm at least 5 minutes before CARAVAN's first alarm in the regions the drift reaches through vehicles, within the work 3 false-alarm budget? And how much of Flash's S2 advantage over CARAVAN sits in those regions before CARAVAN alarms?

## Data
- Work 3 P4 logs (frozen 0df42e4; 468 runs; test pools), read only through the link `artifacts/work3_live` → `fedran_work3/artifacts/work3`.
- Blocks: districts (dA, dB × traffic 42–44 × seeds 1–2; 12 blocks) and road class (B2a, B2b × traffic 44 × seeds 1–3; 6 blocks).
- Levels: no change (calibration), S1, **S2 (primary)**.
- Signals come from CARAVAN's runs (`p4_trig_D1c_val`). A mechanism added on top of CARAVAN sees exactly these logs until it first acts. Gap decomposition also uses `p4_flash` (the same vehicle-rounds are evaluated in both).
- **Caveat, declared now:** P4 used the test pools. Step 0 is exploratory on them, so step 2 must confirm on data not used here (new traffic or training seeds).

## Definitions
- Rounds of 10 s; round 360 = 08:00; runs end at round 720.
- **Origin region:** where the drift starts (districts D3, onset 360; road city street, 360).
- **Reached regions:** all others (districts D2 420, D1 480, D0 540; road residential 480). The districts form a chain D0–D1–D2–D3.
- **Exposure E_g:** first round in which a converted vehicle trains in region g. This uses the conversion flags (oracle) and only defines the evaluation window.
- **CARAVAN's first alarm T_C(g):** first D1c alarm in g at or after E_g (manifest `policy.alarms`). It is 720 (censored) if there is none.
- **Server view (label-free):** for every trained vehicle-round, the server knows the region, the synced flag and the values the vehicle reports. A vehicle's visit to g starts at its first trained round in g after a round elsewhere. A row of g is a "recent visitor of h" if the same vehicle trained in region h within the last L = 60 rounds (10 min).
- **Rows used:** synced to g and at least SKIP = 3 rounds (30 s) into the visit. This removes the crossing transient (VEDRA Prop. 3, about 12 s).

## Proxies (all fixed before the P4 run)

| Proxy | Statistic per region g and round r | Cooperative |
|---|---|---|
| R0_pop_err | mean error rate of g's published model on its vehicles' batches, last W = 12 rounds | no (population reference) |
| M1_neigh_kept | alarm at every adaptation that a neighbour of g keeps after validation (CARAVAN's decisions; "precautionary adaptation") | yes |
| M2_err | max over h ≠ g of [mean error rate of recent visitors of h − mean of the others], last W rounds, ≥ 3 rows per group | yes |
| M2_loss | as M2_err, on the vehicle's own pre-update training loss | yes |
| M2_dir | as M2_err, cosine distance between the two groups' mean (normalised) update sketches | yes |
| M3_v2v | max over h of [mean sketch cosine distance of mixed V2V contacts (one recent visitor of h, one not) − that of contacts with no recent visitor], last 30 contacts of each kind (window start < 60 rounds back), both ends in g and synced | yes |

- **Standardisation (primary):** robust Z, (x − median) / (1.4826 MAD), against the fixed reference rounds [180, 360) (07:30–08:00). This reference lies before any onset at every level and is the same for all levels. A rolling reference ([r − 360, r − 60), as work 3's context detectors) would absorb a drift that arrives over 10–30 min. It is reported as **sensitivity only**.
- **Alarms:** Z > τ from round 360, then quiet for 25 rounds (work 3 rule).
- **Calibration:** per layout, τ = the smallest value on the grid 1.5, 1.75, …, 20 with ≤ 0.5 false alarms per region-hour over the no-change runs (all regions, rounds 360–720). If no τ meets the budget, the proxy is ineligible. M1 has no threshold: it is eligible if its no-change rate is ≤ 0.5 per region-hour. The false-alarm rate is in sample by construction.

## Go / no-go (S2)
- **Unit:** (block, reached region) with an exposure.
- **Lead:** T_C(g) − T_P(g), where T_P is the proxy's first alarm at or after E_g. A unit without a proxy alarm has lead −∞.
- **A block succeeds** if the median lead over its reached regions is ≥ 30 rounds (5 min). Districts have 3 reached regions per block; road class has 1.
- **A proxy passes** if it is eligible and succeeds in more than half of the 18 blocks (≥ 10).

| Result | Verdict |
|---|---|
| a cooperative proxy (M1, M2_*, M3) passes | **GO** |
| only R0 passes | **GO (POPULATION SIGNAL ONLY):** the lead needs no cooperation; work 4's mechanism would be population-level detection |
| none passes | **NO-GO** |

If a cooperative proxy passes and R0 passes too, the verdict says so. The lead alone then does not show that cooperation is needed, and step 1 must compare every mechanism against R0.

Six proxies are tested, so "any passes" has multiplicity. Step 1 (validation pools) and step 2 (fresh data) are the confirmation.

## Reported (descriptive)
- Per proxy and level (S1, S2):
  - blocks succeeding (overall and per layout);
  - units detected;
  - units with lead ≥ 5 min;
  - median and quartiles of lead among detected units;
  - proxy alarms between round 360 and exposure (early false alarms).
- **Oracle separability (upper bound of the signal, H1):** AUC of converted vs unconverted rows (synced, past the transient) in each reached region between exposure and the region's onset. Signals: error rate, loss, gradient norm, divergence, sketch distance to the unconverted mean. Units need ≥ 5 rows of each kind.
- **Propagation descriptives:**
  - exposure minus onset;
  - carriers (converted vehicles) before onset;
  - CARAVAN detection count and alarm minus onset, for origin vs reached regions.
- **Gap decomposition (S2 primary, S1 too):**
  - whole-run gap Flash − CARAVAN (rows from round 180) split into cells: role (origin / reached) × period (before exposure / carried and undetected: exposure ≤ r < min(onset, T_C) / own and undetected: onset ≤ r < T_C / after CARAVAN's alarm);
  - each cell contributes 100 · Σ(Flash − CARAVAN) / N, so the cells add up to the gap;
  - mean and 95 % t interval over blocks: all, districts, road.
  - **Reading rule:** the "undetected" cells of reached regions bound what earlier detection could recover; "after_alarm" and "before_exposure" are the recovery-speed / continuous-training part (risk 4 of the project).
- **Sensitivity:** the whole calibration and go/no-go with rolling Z.

## Code and outputs
- `vehicular/work4_step0.py`; run once: `python -m vehicular.work4_step0 --out artifacts/work4/step0` → `step0_analysis.json`, `step0_units.csv`.
- Developed on work 3's readiness logs (validation pools, districts t42, 4 blocks, `--dev`) to check the pipeline. Nothing was tuned on them: every constant above was set before the dev run, except the R0 note added to the verdict.

## Limits
- One city, synthetic label swaps, and a propagation model in which a vehicle converts at its first visit to a region past its onset.
- Offline: M1 is CARAVAN's own decisions, not a re-run with warnings. Leads are upper bounds on what a closed-loop mechanism gets, since acting changes later logs.
- "Recent visitor of h" uses trained rounds only (the server sees uploads, not presence).
