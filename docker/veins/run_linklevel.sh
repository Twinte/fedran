#!/bin/bash
# Run every link-level calibration case (vehicular.linklevel make) in Veins.
# Inside john-veins:5.3.1-sumo1.14-fedran with /root_ll = artifacts/vehicular/linklevel (rw).
set -uo pipefail
set +u; source /opt/omnetpp/setenv -f >/dev/null; set -u
export HOME=/tmp
cd /root_ll
netconvert --node-files road.nod.xml --edge-files road.edg.xml -o road.net.xml --no-turnarounds true >/dev/null
python3 /opt/veins/bin/veins_launchd -c sumo -d -L /root_ll/launchd.log </dev/null >/dev/null 2>&1
sleep 2
for run in $(python3 -c "import json;print(' '.join(json.load(open('runs.json'))['runs']))"); do
  W=/tmp/ll_$run; rm -rf $W; mkdir -p $W; cd $W
  cp /opt/fedran_transfer/omnetpp.ini /opt/fedran_transfer/config.xml /root_ll/road.net.xml .
  cp /root_ll/$run/* .
  # Outputs of this run go to its own directory.
  sed -i "s#/out/#/root_ll/$run/#g" validation.ini road.sumo.cfg
  start=$(date +%s)
  timeout 600 opp_run -l /opt/veins/src/veins -l /opt/fedran_transfer/fedran_transfer \
      -n /opt/veins/src/veins:/opt/fedran_transfer -u Cmdenv -c General omnetpp.ini \
      --result-dir=/root_ll/$run/omnet_results > /root_ll/$run/veins.log 2>&1
  echo "$run exit=$? wall=$(( $(date +%s) - start ))s $(grep -E '<!> Error' /root_ll/$run/veins.log | head -1)"
  cd /root_ll
done
