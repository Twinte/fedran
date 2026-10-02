#!/bin/bash
# Isolates the clock-offset hypothesis on the working Erlangen example:
# same scenario, SUMO <begin> = 0 versus 100 s, nodes counted in results.
set -uo pipefail
set +u; source /opt/omnetpp/setenv -f >/dev/null; set -u
python3 /opt/veins/bin/veins_launchd -c sumo -d -L /tmp/launchd.log
sleep 2
for BEGIN in 0 100; do
  W=/tmp/erl$BEGIN; cp -r /opt/veins/examples/veins $W; cd $W
  sed -i "s#<begin value=\"[0-9.]*\"/>#<begin value=\"$BEGIN\"/>#" erlangen.sumo.cfg
  grep -o '<begin value="[0-9.]*"/>' erlangen.sumo.cfg
  /opt/veins/bin/veins_run -u Cmdenv -c Default --sim-time-limit=150s \
      --'*.manager.trafficLightModuleType=""' --cmdenv-express-mode=true > log.txt 2>&1
  echo "begin=$BEGIN exit=$? events=$(grep -oE 'event #[0-9]+' log.txt | tail -1) nodes=$(grep -oE 'node\[[0-9]+\]' results/Default-#0.sca | sort -u | wc -l)"
  grep "<!>" log.txt | tail -2
done
