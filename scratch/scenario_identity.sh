#!/bin/bash
# Identity checks for the scenario generalization (branch scenario-generic, worktree fedran_gen).
# Old code = ~/ResearchFL/fedran (frozen, afe9b42); new code = ~/ResearchFL/fedran_gen.
set -u
PY=~/miniconda3/envs/fedran/bin/python
NEW=~/ResearchFL/fedran_gen; OLD=~/ResearchFL/fedran
A=$NEW/artifacts/vehicular
cd $NEW
echo "START $(date -Is)"

# 1. replay block, old vs new code (GPU 1), in background
export CUDA_VISIBLE_DEVICES=1 FEDRAN_THREADS=4 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN="--config configs/vehicular/main_most_corrected.json --assignment cNight_rDay --seed 1 --configuration full_nominal --eval-split val"
(cd $OLD && nice -n 19 $PY -m vehicular.main_run $RUN --run-tag idcheck_old > $NEW/scratch/logs/idcheck_old.log 2>&1) &
(cd $NEW && nice -n 19 $PY -m vehicular.main_run $RUN --run-tag idcheck_new > $NEW/scratch/logs/idcheck_new.log 2>&1) &

# 2. inputs re-prepared with the new code from the same SUMO traces
$PY - <<'PY'
import json
c = json.load(open("configs/vehicular/main_most_corrected.json"))
c["output_dir"] = "../../artifacts/vehicular/_idcheck_prepare"
json.dump(c, open("configs/vehicular/_idcheck_prepare.json", "w"), indent=1)
PY
mkdir -p $A/_idcheck_prepare && ln -sfn ../main_most/traffic $A/_idcheck_prepare/traffic
nice -n 19 $PY -m vehicular.prepare_main --config configs/vehicular/_idcheck_prepare.json > scratch/logs/idcheck_prepare.log 2>&1
echo "== prepare identity"
for f in traces.parquet visits.parquet cohort.json rsus_nominal.json rsus_sparse.json contacts_nominal.parquet contacts_sparse.parquet; do
  a=$(sha256sum $A/main_most_corrected/inputs/$f | cut -c1-16); b=$(sha256sum $A/_idcheck_prepare/inputs/$f | cut -c1-16)
  [ "$a" = "$b" ] && echo "SAME $f" || echo "DIFF $f $a $b"
done

# 3. Monaco reference readiness report
nice -n 19 $PY -m vehicular.scenario_report --config configs/vehicular/main_most_corrected.json \
  --out $A/scenario_report_most.json > scratch/logs/scenario_report_most.log 2>&1 && echo "report written"

# 4. frozen analyses with the new code
nice -n 19 $PY -m vehicular.corrected_analysis --out /tmp/idc_corrected.json --workers 8 > scratch/logs/idcheck_corrected.log 2>&1
nice -n 19 $PY -m vehicular.shift_analysis analyze --out /tmp/idc_shift.json > scratch/logs/idcheck_shift.log 2>&1
echo "== analysis identity"
$PY - <<'PY'
import json
for new, old in (("/tmp/idc_corrected.json", "artifacts/vehicular/corrected_analysis.json"),
                 ("/tmp/idc_shift.json", "artifacts/vehicular/shift_analysis.json")):
    try:
        a, b = json.load(open(new)), json.load(open(old))
        print("SAME" if a == b else "DIFF", old, "" if a == b else [k for k in set(a) | set(b) if a.get(k) != b.get(k)])
    except Exception as e:
        print("ERROR", old, e)
PY

wait
echo "== replay identity"
R=$A/main_most_corrected
for t in idcheck_old idcheck_new; do sha256sum $R/runs_$t/cNight_rDay/seed1/full_nominal/transitions.jsonl | cut -c1-16; done
$PY -c "import json; a,b=[json.load(open('$R/runs_'+t+'/cNight_rDay/seed1/full_nominal/manifest.json')) for t in ('idcheck_old','idcheck_new')]; print('server_hashes equal:', a['server_hashes']==b['server_hashes'], '| log equal:', a['log']==b['log'])"
echo "ALL DONE $(date -Is)"
