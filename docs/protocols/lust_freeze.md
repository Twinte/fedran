# VEDRA in a second city: LuST (Luxembourg) — frozen plan

Status: **FROZEN 2026-10-23, approved by the author ("approved, launch the campaign").** This
file, the configs, the readiness reports and the analysis code are committed and pushed **before
the first test-pool run**, with hashes in `configs/vehicular/LUST_FROZEN_SHA256`. The MoST
campaigns and their protocols (`vedra_corrected_freeze.md`, `shift_freeze.md`) are not changed.
Code: branch `scenario-generic` (identity-checked against the frozen MoST code, 2026-10-23).

## 1. Why

All VEDRA results come from one city (MoST, Monaco). A professor asked for a second scenario
(2026-10-23). The Aveiro scenario is expected later; LuST (Codeca et al., public SUMO scenario of
Luxembourg, MIT licence, commit 5edb7ec) is used now. Only mobility changes: data pools,
assignments, models, learning, radio model and analyses are those of the MoST campaigns. The study
asks whether the two headline results hold in another city, and checks predictions of the
analytical model about the quantities in which the cities differ.

## 2. Hypotheses

- **H-L1 (BDD100K, primary):** as `vedra_corrected_freeze.md`: the control-adjusted arrival gap at
  60 s grows with ResNet-18 MMD, with difficulty as covariate (9 assignments, 6 df).
- **H-L2 (SHIFT, primary):** as `shift_freeze.md`: the same with weather-level fixed effects
  (36 assignments, 24 df).

Each has its own frozen verdict with the MoST rule: **supported** if β1 > 0 and p < 0.05;
**not supported** if the upper 95 % bound of the effect over the MMD span is below the margin
(1.5 pp BDD100K; 3.0 pp SHIFT); **inconclusive** otherwise.

## 3. Scenario (readiness, outcome-free; `scenario_report.py`)

LuST `dua.actuated.sumocfg`, SUMO 1.14.0, traffic 04:00–09:00, window 07:00–09:00, vehicle types
passenger1–5 (buses excluded), induction-loop detectors and polygons not loaded. Same cohort rule
(1,000 vehicles, ≥ 300 s in the window, keyed hash), road-class regions (motorway/trunk outside both
regions, as in MoST), radio model and RSU rule (300 m nominal, 600 m sparse), parked cars switched
off (≥ 60 s below 0.1 m/s). Traffic seeds 42/43/44.

Readiness, traffic seed 42 (MoST in brackets): driving time city / residential / motorway
70 / 9 / 21 % (77 / 23 / 0.3); city share within the study regions 88 % (77); parked share 11 %
(85.5); median presence 11 min (64); crossings 1,959 (2,110), none through a motorway (0);
returns 68 % (68); stay median 72 s, 25 % < 30 s (129 s, 16 %); coverage of driving time 79 %
(77.5); RSUs 741 (282). SUMO: 75,323 vehicles inserted, 224 teleports.

| Traffic seed | 42 | 43 | 44 |
|---|---|---|---|
| Vehicles inserted / teleports | 75,323 / 224 | 75,354 / 183 | 75,366 / 143 |
| Driving city / residential / motorway (%) | 70 / 9 / 21 | 68 / 9 / 22 | 68 / 10 / 22 |
| City share in the study regions (%) | 88.5 | 87.8 | 87.4 |
| Parked share (%) | 11.0 | 11.7 | 10.6 |
| Crossings (through a motorway) | 1,959 (0) | 1,966 (0) | 2,059 (0) |
| Returns (%) | 68 | 69 | 70 |
| Stay median (s); < 30 s (%) | 72; 25 | 72; 26 | 75; 25 |
| Driving time covered, 300 m (%) | 78.9 | 79.1 | 78.8 |

## 4. Fixed settings

- **BDD100K campaign:** configs `main_lust{,_traffic43,_traffic44}_corrected.json` = the MoST final
  setup (`main_most*_corrected.json`) with the LuST scenario keys. Warm models and distances are
  the MoST ones (`warm` → `main_most_shared/warm`, `bdd` → `main_most/bdd`). The parking-threshold
  sensitivity of the MoST campaign is not repeated.
- **SHIFT campaign:** configs `shift_lust{,_traffic43,_traffic44}.json` = `shift_most*.json`
  (warm-up lr 0.1, local lr 0.003, horizons 10–600 s, SHIFT pools) with the LuST scenario keys;
  `warm` and `bdd` link to `shift_most`.

## 5. Runs

- BDD100K: 9 assignments × traffic 42/43/44 × training seeds 1/2/3 × {`full_nominal`,
  `unchanged_full_nominal`, `local`} = **243 runs**, test pools.
- SHIFT: 36 × 3 × 3 × 3 = **972 runs**, test pools.
- Order: BDD100K, then SHIFT. GPU 1 only, 4 in parallel, nice 19. A failed run is re-run
  deterministically. Script `scratch/lust_campaign.sh`; the analyses run automatically at the end.
- Expected cost (smoke runs: 60 rounds in 12–14 s alone): about 4–5 h for BDD100K and 16–20 h for
  SHIFT with 4 runs in parallel, depending on the load of GPU 1.

## 6. Primary analyses (run once each, on the complete campaign)

- BDD100K: `corrected_analysis.py --configs <3 LuST configs> --sensitivity none --previous
  artifacts/vehicular/corrected_analysis.json --previous-key primary --protocol
  docs/protocols/lust_freeze.md --out artifacts/vehicular/lust_corrected_analysis.json`.
  Metadata (MMD, difficulty) from `main_analysis.json`, as in MoST.
- SHIFT: `shift_analysis.py analyze --configs <3 LuST configs> --protocol
  docs/protocols/lust_freeze.md --out artifacts/vehicular/shift_lust_analysis.json`. Metadata from
  `artifacts/shift/readiness/metadata.json`, as in MoST.

All secondaries of the two MoST protocols are reported unchanged (local vehicles, collaboration
benefit, Spearman, per direction, impact characterization, graded below 0.20, leave-one-domain-out,
other outcomes and horizons, cumulative deficit, process counts). In the BDD100K analysis,
"vs_original_campaign" compares LuST with the MoST final campaign, assignment by assignment.

## 7. Comparison with MoST (`lust_analysis.py`, declared)

1. Verdicts side by side.
2. Assignment values, LuST minus MoST: mean difference with 95 % t-interval over assignments, and
   Pearson r (9 BDD100K, 36 SHIFT assignments).
3. Absolute collaboration benefit at 60 s, both cities.
4. **SHIFT direction contrast:** mean primary value of assignments with fog only in the
   residential region minus those with fog only in the city-street region (8 each). MoST:
   5.79 − 0.51 = **5.28 pp**.

## 8. Predictions of the analytical model (declared now; descriptive, no new tests)

- **P1 (Proposition 1):** severity is a property of the data difference, so H-L1 and H-L2 have the
  same verdicts as in MoST, and the assignment values correlate with MoST's (r > 0).
- **P2 (direction, Proposition 2 and the carried model):** the fleet carries city-street models even
  more than in MoST (88 % vs 77 % of study-region driving), so the SHIFT direction contrast stays
  positive and is not smaller than in MoST (≥ 5.28 pp, up to noise).
- **P3 (Proposition 3, stays):** stays are shorter (median 72 s vs 129 s; 25 % vs 16 % below 30 s),
  so a larger share of crossings ends before the vehicle has adapted: the cumulative deficit per
  second and the impact measures of degraded time are expected to be at least as large as in MoST
  relative to the arrival gap.
- **P4 (collaboration):** collaboration remains beneficial (positive benefit at 60 s in most
  assignments). Its size may differ: vehicles are present for 11 min instead of 64 and start from the
  regional model when they appear.

## 9. Reading rules (declared now)

- Both verdicts as in MoST → the paper states that the severity relation replicates in a second city
  with different traffic (much less parking, shorter stays, motorways); MoST remains the main
  scenario and LuST is reported as replication (P1) or robustness (P2).
- A different verdict in LuST → reported as such, with the readiness differences (§3) as candidate
  explanations; the MoST results are not changed.
- Predictions P2–P4 are descriptive; a failed prediction is reported and discussed, not tested.
- No setting is changed after any outcome of these campaigns is seen.

## 10. Before freezing (checklist)

1. Inputs, parking and readiness reports for traffic 43 and 44.
2. SHIFT configs and output-dir links (`scratch/lust_setup.sh`).
3. Smoke run per traffic seed and campaign (60 rounds, validation pools); cost estimate.
4. `lust_analysis.py` tested (`tests/test_vehicular_scenario.py`); full suite passes.
5. Hashes (`LUST_FROZEN_SHA256`), commit + push; author's approval; then launch.

## 11. Pre-freeze checks (done 2026-10-23, before any test-pool run)

- Items 1–2 done (table in §3; links: `warm`/`bdd` of `main_lust*_corrected` → MoST BDD100K;
  `inputs` of `shift_lust*` → `main_lust*_corrected/inputs`, `warm`/`bdd` → `shift_most`).
- Smoke runs (60 rounds, seed 1, validation pools, `full_nominal`; BDD100K cNight_rDay and SHIFT
  cFair_rFog), traffic 42 / 43 / 44: 3,557 / 3,370 / 3,580 trained and 153 / 90 / 135 parked
  vehicle-rounds; upload completion 0.94 / 0.95 / 0.94; download completion 0.94 / 0.95 / 0.95.
  (MoST corrected smoke: about 4,000 trained vs 16,800 parked vehicle-rounds; completion 0.94.)
- Tests: full suite passes (99), including the comparison code.
- Code: `zones.road_class` also strips `.bridge`/`.tunnel` suffixes (7 LuST edges); MoST has no such
  edge types, so its regions are unchanged.
