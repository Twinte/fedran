#!/bin/bash
# Compatibility test B: MoST (commit b29b2f6, SUMO 1.14.0) driven by Veins 5.3.1.
# Only passenger-class cars become Veins nodes; other vTypes are not instantiated.
# Usage inside the image: test_b_most.sh <begin_s> <duration_s>
set -uo pipefail
set +u; source /opt/omnetpp/setenv -f >/dev/null; set -u
BEGIN=${1:-25200}; DURATION=${2:-120}
W=/tmp/mostveins
cp -r /opt/veins/examples/veins $W && cd $W
rm -f erlangen.*
# No building polygons are used: drop the example's obstacle-shadowing model
# (it aborts when no obstacle types are configured). Path loss stays.
python3 - <<'PY'
import re
text = open("config.xml").read()
text = re.sub(r'\s*<AnalogueModel type="SimpleObstacleShadowing"[^>]*>.*?</AnalogueModel>', '', text, flags=re.S)
open("config.xml", "w").write(text)
print("analogue models:", re.findall(r'<AnalogueModel type="([^"]+)"', text))
PY
# Flatten MoST inputs: veins_launchd copies listed files into one directory.
for f in /most/in/most.net.xml /most/in/route/*.xml /most/in/add/*.xml; do cp "$f" .; done
python3 - "$BEGIN" "$DURATION" <<'PY'
import sys, re
begin, duration = float(sys.argv[1]), float(sys.argv[2])
cfg = open("/most/most.sumocfg").read()
cfg = cfg.replace("in/route/", "").replace("in/add/", "").replace("in/", "")  # basenames
cfg = cfg.replace('<begin value="14400"/>', f'<begin value="{begin:g}"/>')
cfg = re.sub(r'<end value="[0-9.]+"/>', f'<end value="{begin + duration + 60:g}"/>', cfg)
cfg = re.sub(r'<output-prefix value="[^"]*"/>', '', cfg)
cfg = re.sub(r'<log value="[^"]*"/>', '', cfg)
cfg = re.sub(r'<verbose value="true"/>', '', cfg)
open("most.sumo.cfg", "w").write(cfg)
files = [name for value in re.findall(r'value="([^"]+\.xml)"', cfg)
         for name in value.split(",")]
with open("most.launchd.xml", "w") as out:
    out.write('<?xml version="1.0"?>\n<launch>\n')
    for name in sorted(set(files)):
        out.write(f'  <copy file="{name}"/>\n')
    out.write('  <copy file="most.sumo.cfg" type="config"/>\n</launch>\n')
print("launch files:", len(set(files)))
PY
# Detach the launcher from this script's stdout, or a caller's pipe never closes.
python3 /opt/veins/bin/veins_launchd -vv -c sumo -d -L /tmp/launchd.log </dev/null >/dev/null 2>&1
sleep 2
CLIENTS="passenger1 passenger2a passenger2b passenger3 passenger4 taxi uber"
if [ "${FILTER:-clients}" = "all" ]; then
  MT="*=org.car2x.veins.nodes.Car"; MN="*=node"; MD="*=car"
else
  MT=""; for t in $CLIENTS; do MT="$MT $t=org.car2x.veins.nodes.Car"; done; MT="${MT# } *=0"
  MN=""; for t in $CLIENTS; do MN="$MN $t=node"; done; MN="${MN# } *=0"
  MD=""; for t in $CLIENTS; do MD="$MD $t=car"; done; MD="${MD# } *=0"
fi
# Veins 5.3.1 assumes SUMO time == OMNeT++ time (tested: a non-zero SUMO begin
# loses vehicles). OMNeT++ skips empty time for free, so connect at BEGIN: the
# two clocks are then identical. Update interval = MoST step-length (0.25 s).
END=$((BEGIN + DURATION))
timeout ${VEINS_TIMEOUT:-900} /opt/veins/bin/veins_run -u Cmdenv -c Default --sim-time-limit=${END}s \
    --'**.vector-recording=false' \
    --'*.manager.connectAt='"${BEGIN}"'s' --'*.manager.firstStepAt='"${BEGIN}"'.25s' \
    --'*.manager.updateInterval=0.25s' \
    --'*.manager.trafficLightModuleType=""' \
    --'*.manager.launchConfig=xmldoc("most.launchd.xml")' \
    --'*.manager.moduleType="'"$MT"'"' --'*.manager.moduleName="'"$MN"'"' \
    --'*.manager.moduleDisplayString="'"$MD"'"' \
    --'*.playgroundSizeX=11000m' --'*.playgroundSizeY=7000m' --'*.playgroundSizeZ=100m' \
    --'*.obstacles.obstacles=xml("<obstacles/>")' \
    --'*.node[*].appl.sendBeacons='"${BEACONS:-false}" --'*.rsu[*].appl.sendBeacons='"${BEACONS:-false}" \
    --cmdenv-express-mode=true --cmdenv-status-frequency=20s \
    > /tmp/veins_most.log 2>&1
code=$?
grep -E "Event #|time limit|Calling finish|<!>|rror" /tmp/veins_most.log | tail -14
echo "--- launchd:"; grep -iE "starting sumo|error|warning" /tmp/launchd.log | head -5
echo "--- module kinds in scalars:"
cut -d" " -f2 results/Default-#0.sca 2>/dev/null | grep -E "^RSU" | sed -E "s/\[[0-9]+\]/[]/g; s/\.(nic|appl|mobility|veinsmobility).*//" | sort | uniq -c | sort -rn | head -6
echo "distinct node indices: $(grep -oE 'node\[[0-9]+\]' results/Default-#0.sca 2>/dev/null | sort -u | wc -l)"
echo "--- nodes created / packets (scalars):"
grep -cE "^scalar .*node\[[0-9]+\]\.appl " results/Default-#0.sca 2>/dev/null | sed 's/^/appl scalar lines: /'
grep -E "^scalar .*node\[[0-9]+\]\.appl\s+(generatedBSMs|receivedBSMs)" results/Default-#0.sca 2>/dev/null \
  | awk '{s[$3]+=$4; n[$3]++} END {for (k in s) print k, "sum="s[k], "nodes="n[k]}'
echo "VEINS_EXIT_CODE=$code"
