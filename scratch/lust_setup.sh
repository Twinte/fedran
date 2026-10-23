#!/bin/bash
# LuST campaigns: SHIFT configs, output-dir links (warm models and distances shared with MoST), smoke runs.
# Validation pools only; no test-pool run. Waits for the seed 43/44 inputs.
set -u
PY=~/miniconda3/envs/fedran/bin/python
cd ~/ResearchFL/fedran_gen
until grep -qs "ALL DONE" scratch/logs/lust_prepare_seeds.log; do sleep 30; done
grep -h "DONE\|FAILED" scratch/logs/lust_seed43.log scratch/logs/lust_seed44.log
$PY - <<'PY'
import json
for t in ("", "_traffic43", "_traffic44"):
    lust = json.load(open(f"configs/vehicular/main_lust{t}_corrected.json"))
    c = json.load(open(f"configs/vehicular/shift_most{t}.json"))
    for k in ("kind", "scenario_url", "scenario_commit", "scenario_dir", "sumocfg", "network", "traffic"):
        c[k] = lust[k]
    for k in ("window", "client_vehicle_types", "cohort", "radio", "parked_inactive"):
        c["main"][k] = lust["main"][k]
    c["output_dir"] = f"../../artifacts/vehicular/shift_lust{t}"
    c["status"] = "VEDRA on SHIFT with LuST mobility (docs/protocols/lust_freeze.md)" + (f", traffic {lust['traffic']['seed']}" if t else "")
    json.dump(c, open(f"configs/vehicular/shift_lust{t}.json", "w"), indent=1)
print("SHIFT LuST configs written")
PY
A=artifacts/vehicular
for t in "" _traffic43 _traffic44; do
  ln -sfn ../main_most_shared/warm $A/main_lust${t}_corrected/warm
  ln -sfn ../main_most/bdd $A/main_lust${t}_corrected/bdd
  mkdir -p $A/shift_lust$t
  ln -sfn ../main_lust${t}_corrected/inputs $A/shift_lust$t/inputs
  ln -sfn ../shift_most/warm $A/shift_lust$t/warm
  ln -sfn ../shift_most/bdd $A/shift_lust$t/bdd
done
echo "links done"
export CUDA_VISIBLE_DEVICES=1 FEDRAN_THREADS=4 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for t in "" _traffic43 _traffic44; do
  for spec in "main_lust${t}_corrected cNight_rDay" "shift_lust$t cFair_rFog"; do
    set -- $spec
    s=$(date +%s)
    nice -n 19 $PY -m vehicular.main_run --config configs/vehicular/$1.json --assignment $2 --seed 1 \
      --configuration full_nominal --eval-split val --run-tag smoke --max-rounds 60 > scratch/logs/smoke_$1.log 2>&1 \
      && echo "smoke ok $1 $2 $(( $(date +%s) - s )) s" || echo "smoke FAILED $1 $2"
    $PY -c "import json; m=json.load(open('$A/$1/runs_smoke/$2/seed1/full_nominal/manifest.json')); print('  ', {k: m['log'].get(k) for k in ('trained_vehicle_rounds','parked_vehicle_rounds','uploads_ok','uploads_failed','downloads_ok','downloads_failed')})"
  done
done
echo "ALL DONE"
