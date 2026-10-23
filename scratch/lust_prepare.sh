#!/bin/bash
# LuST second scenario: traffic (seed 42), inputs, parking, readiness report. No learning runs.
set -eu
PY=~/miniconda3/envs/fedran/bin/python
cd ~/ResearchFL/fedran_gen
C=configs/vehicular/main_lust_corrected.json
rm -rf configs/vehicular/_lust_smoke.json artifacts/vehicular/_lust_smoke
echo "START $(date -Is)"
/usr/bin/time -f "sumo wall %e s, max RSS %M KB" nice -n 19 $PY -m vehicular.most --config $C
echo "SUMO DONE $(date -Is)"
/usr/bin/time -f "prepare wall %e s" nice -n 19 $PY -m vehicular.prepare_main --config $C | tail -30
echo "PREPARE DONE $(date -Is)"
nice -n 19 $PY -m vehicular.parking --config $C
nice -n 19 $PY -m vehicular.scenario_report --config $C --out artifacts/vehicular/main_lust_corrected/scenario_report.json > /dev/null
echo "REPORT DONE $(date -Is)"
echo "ALL DONE"
