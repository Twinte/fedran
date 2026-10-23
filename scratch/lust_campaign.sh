#!/bin/bash
# VEDRA in LuST (docs/protocols/lust_freeze.md): BDD100K final setup, then SHIFT. Re-running skips finished runs.
set -e
cd ~/ResearchFL/fedran_gen
PY=~/miniconda3/envs/fedran/bin/python
export CUDA_VISIBLE_DEVICES=1 FEDRAN_THREADS=4 OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sha256sum -c configs/vehicular/LUST_FROZEN_SHA256
mkdir -p scratch/logs/lust_campaign
BDD="cDay_rDay cDay_rDusk cDay_rNight cDusk_rDay cDusk_rDusk cDusk_rNight cNight_rDay cNight_rDusk cNight_rNight"
SHIFT="cFair_rFair cFair_rOverc cFair_rRain cFair_rHrain cFair_rFog cFair_rHfog
   cOverc_rFair cOverc_rOverc cOverc_rRain cOverc_rHrain cOverc_rFog cOverc_rHfog
   cRain_rFair cRain_rOverc cRain_rRain cRain_rHrain cRain_rFog cRain_rHfog
   cHrain_rFair cHrain_rOverc cHrain_rRain cHrain_rHrain cHrain_rFog cHrain_rHfog
   cFog_rFair cFog_rOverc cFog_rRain cFog_rHrain cFog_rFog cFog_rHfog
   cHfog_rFair cHfog_rOverc cHfog_rRain cHfog_rHrain cHfog_rFog cHfog_rHfog"
run_all() {   # $1 = config prefix list, $2 = assignments
  { for s in 1 2 3; do for c in $1; do for a in $2; do
      for k in full_nominal unchanged_full_nominal local; do echo "$c $a $s $k"; done; done; done; done; } |
  PY=$PY xargs -P 4 -L 1 sh -c '
    m=artifacts/vehicular/$0/runs/$1/seed$2/$3/manifest.json
    if grep -qs "\"eval_split\": \"test\"" $m; then echo "skip $0 $1 $2 $3"; exit 0; fi
    nice -n 19 $PY -m vehicular.main_run --config configs/vehicular/$0.json --assignment $1 --seed $2 --configuration $3 > scratch/logs/lust_campaign/$0_$1_$2_$3.log 2>&1 \
      && echo "ok $0 $1 $2 $3 $(date +%F_%T)" || echo "FAILED $0 $1 $2 $3 $(date +%F_%T)"'
}
L="configs/vehicular/main_lust_corrected.json configs/vehicular/main_lust_traffic43_corrected.json configs/vehicular/main_lust_traffic44_corrected.json"
S="configs/vehicular/shift_lust.json configs/vehicular/shift_lust_traffic43.json configs/vehicular/shift_lust_traffic44.json"
echo "[BDD runs] $(date '+%F %T')"
run_all "main_lust_corrected main_lust_traffic43_corrected main_lust_traffic44_corrected" "$BDD"
echo "[BDD analysis] $(date '+%F %T')"
nice -n 19 $PY -m vehicular.corrected_analysis --configs $L --sensitivity none \
  --previous artifacts/vehicular/corrected_analysis.json --previous-key primary \
  --protocol docs/protocols/lust_freeze.md --out artifacts/vehicular/lust_corrected_analysis.json --workers 8 \
  && echo "LUST BDD ANALYSIS DONE" || echo "LUST BDD ANALYSIS NOT RUN"
echo "[SHIFT runs] $(date '+%F %T')"
run_all "shift_lust shift_lust_traffic43 shift_lust_traffic44" "$SHIFT"
echo "[SHIFT analysis] $(date '+%F %T')"
nice -n 19 $PY -m vehicular.shift_analysis analyze --configs $S --protocol docs/protocols/lust_freeze.md \
  --out artifacts/vehicular/shift_lust_analysis.json && echo "LUST SHIFT ANALYSIS DONE" || echo "LUST SHIFT ANALYSIS NOT RUN"
$PY -m vehicular.lust_analysis --out artifacts/vehicular/lust_comparison.json && echo "LUST COMPARISON DONE" || echo "LUST COMPARISON NOT RUN"
echo "LUST CAMPAIGN END $(date '+%F %T')"
