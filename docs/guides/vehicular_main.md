# Main vehicular arm: MoST + BDD100K build (M0–M4 status)

Built 2026-10-02 on galactus, following the [framework plan](../protocols/vehicular_framework.md). Everything here is **draft until the M5 freeze**: no campaign result has been inspected beyond pipeline counts.

## Author decisions recorded 2026-10-02

| Decision | Choice | Basis |
|---|---|---|
| Region map | Road class: primary/secondary/tertiary → `city street`; residential/living/service/unclassified → `residential`; junction interiors keep the previous region | Matches BDD100K `scene` tags; longest dwell (median 123 s) and most balanced occupancy (54/46 %) among the candidates measured on the trace |
| Severity range | Each block assigns a BDD domain (scene × time of day) to each region; 9 assignments | Monaco gives one region pair (car highway occupancy 0.1 %); per-block assignment yields a range of measured distances with near-constant label shift |
| Input/model | 32×32 crops, existing SmallCNN (10 BDD categories) | Comparability with pilot/robustness/diagnostic |

## Pipeline and commands

Run from the project root with the `fedran` conda env (Python 3.13, torch 2.14+cu130).

```bash
python -m vehicular.most --config configs/vehicular/main_most.json            # MoST traffic, SUMO 1.14.0, FCD 1 s
python -m vehicular.bdd_supervisely --dataset-root artifacts/bdd100k_download/supervisely --output-dir artifacts/vehicular/main_most/bdd
python -m vehicular.bdd --train-labels artifacts/vehicular/main_most/bdd/frames_train.json --train-images artifacts/bdd100k_download/supervisely/train/img \
   --heldout-labels artifacts/vehicular/main_most/bdd/frames_heldout.json --heldout-images artifacts/bdd100k_download/supervisely/val/img \
   --output artifacts/vehicular/main_most/bdd/crop_index.parquet --seed 20261002
python -m vehicular.crops --spec configs/vehicular/bdd_pools.json             # 6 domains x train/val/test
python -m vehicular.domains --pool-dir artifacts/vehicular/main_most/bdd/pools --pools city_day_train city_night_train city_dusk_train res_day_train res_night_train res_dusk_train --output artifacts/vehicular/main_most/bdd/domain_distances.json
python -m vehicular.prepare_main --config configs/vehicular/main_most.json    # traces, visits, cohort, RSUs, contacts
python -m vehicular.main_run --config configs/vehicular/main_most.json --prepare-warm 1 2 3
python -m vehicular.main_run --config configs/vehicular/main_most.json --assignment cDay_rNight --seed 1 --configuration full_nominal
python -m vehicular.analyze_main --runs artifacts/vehicular/main_most/runs --distances artifacts/vehicular/main_most/bdd/domain_distances.json --output artifacts/vehicular/main_most/analysis
```

New modules: `most.py`, `bdd_supervisely.py`, `crops.py`, `domains.py`, `zones.py`, `radio.py`, `prepare_main.py`, `schedule.py`, `main_run.py`, `analyze_main.py`; `mobility.py` (gz, vehicle type, window), `regions.py` (declared assigner, vehicle filter) and `events.py` (indexed replay) were generalized without changing fixture behaviour. Tests: 59 pass.

## Inputs produced

- **Traffic:** MoST commit b29b2f6, SUMO 1.14.0, seed 42, 04:00–14:00 characterization run. Study window 07:00–09:00 with traffic warm-up from 04:00 preserved. Client vehicles: vTypes passenger1–4, taxi, uber.
- **BDD100K:** Supervisely export converted with an explicit class map (person→pedestrian, bike→bicycle, motor→motorcycle; lane/drivable area dropped). Splits grouped by recording-session prefix; one session occurred in both official train and val, so its 4 train frames were dropped. Official val is the held-out test split. Crop index: 1,422,649 crops.
- **Pools:** six domains (city street / residential × daytime / night / dawn-dusk); train ≤ 30,000 crops (residential night 24,208; residential dawn-dusk 9,069), val ≤ 3,000, test ≤ 3,000 (residential dawn-dusk 1,735).
- **Domain distances** (model-independent; frozen ImageNet ResNet-18 MMD, pooled-RGB MMD, label TV): cross-region pairs span ResNet MMD 0.054–0.29 with label TV 0.20–0.28; split-half noise ≈ 0.02–0.03.
- **Cohort and radio:** 12,217 eligible cars (≥ 300 s in window); 1,000 selected by keyed hash; 2,169 cohort crossings. RSUs on a square grid snapped to roads: nominal 300 m (282 RSUs), sparse 600 m (93 RSUs). Link model: TR 38.901 UMi-Street Canyon path loss/LOS/shadowing at 5.9 GHz, 10 MHz, 23 dBm, NF 9 dB; Shannon × 0.6 capped at 27 Mb/s, SNR floor 2 dB (the last three are explicit assumptions). Only the best contact per vehicle-second is stored; the replay rule makes this equivalent.

## M4 engineering verification (counts only — no effect sizes inspected)

Block `cDay_rNight`, training seed 1, all 8 configurations of plan §5:

- 2,104/2,110 crossings evaluated (6 lacked a departure state); eligible transitions identical across configurations (paired): city→residential 999/846/640 and residential→city 760/627/478 at 30/60/120 s.
- No missing or NaN outcome field. 3.88 M scheduled observations, none reused.
- Transfer completion: ideal 100 %; nominal 60 % uploads / 66 % downloads; sparse 19 % / 22 %.
- Determinism: a second execution of `local` reproduced the transition file and server hashes exactly.
- Cost: 3.5 min for one configuration alone; ≈ 10–15 min each with 8 in parallel on two GPUs (≈ 5 GiB GPU each). Storage ≈ 30 MB per block.
- Fixes found during verification: GPU allocator fragmentation (expandable segments + periodic cache release), stacked-view retention after vectorized updates, CPU thread oversubscription.

## Not done / open before the freeze

1. **Packet-level comparison (Veins/OMNeT++)**: not installed or run. The communication claim is therefore limited to the analytical model.
2. **Resume:** runs are short and deterministic; a failed run is re-executed from scratch instead of resumed. This deviates from the plan's save/resume check and needs explicit acceptance.
3. **Traffic replication:** only traffic seed 42 is prepared; seeds 43 and 44 were launched (to 09:05) for replication.
4. **Freeze decisions** (author): primary metric (accuracy vs macro accuracy — warm models reach 0.81–0.94 accuracy but only 0.32–0.43 macro accuracy on validation, because cars dominate), primary horizon, eligibility rule, warm-up budget and learning rate (validation-only), number of training seeds per assignment, the pre-declared severity analysis, and meaningful-effect margins.
