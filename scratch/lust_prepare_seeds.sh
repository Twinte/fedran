#!/bin/bash
# LuST traffic seeds 43 and 44 (same rule as MoST: only traffic seed, output_dir and parked-interval path differ).
set -u
PY=~/miniconda3/envs/fedran/bin/python
cd ~/ResearchFL/fedran_gen
$PY - <<'PY'
import json
base = json.load(open("configs/vehicular/main_lust_corrected.json"))
for seed in (43, 44):
    c = json.loads(json.dumps(base))
    c["traffic"]["seed"] = seed
    c["output_dir"] = f"../../artifacts/vehicular/main_lust_traffic{seed}_corrected"
    c["main"]["parked_inactive"]["intervals"] = f"../../artifacts/vehicular/main_lust_traffic{seed}_corrected/parked_intervals_60s.json"
    c["status"] = base["status"] + f" (traffic seed {seed})"
    json.dump(c, open(f"configs/vehicular/main_lust_traffic{seed}_corrected.json", "w"), indent=1)
print("configs written")
PY
run() {
  C=configs/vehicular/main_lust_traffic$1_corrected.json
  nice -n 19 $PY -m vehicular.most --config $C && \
  nice -n 19 $PY -m vehicular.prepare_main --config $C > /dev/null && \
  nice -n 19 $PY -m vehicular.parking --config $C && \
  nice -n 19 $PY -m vehicular.scenario_report --config $C --out artifacts/vehicular/main_lust_traffic$1_corrected/scenario_report.json > /dev/null && \
  echo "SEED $1 DONE $(date -Is)" || echo "SEED $1 FAILED"
}
echo "START $(date -Is)"
run 43 > scratch/logs/lust_seed43.log 2>&1 &
run 44 > scratch/logs/lust_seed44.log 2>&1 &
wait
tail -2 scratch/logs/lust_seed43.log scratch/logs/lust_seed44.log
echo "ALL DONE"
