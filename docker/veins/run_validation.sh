#!/bin/bash
# Run the Veins side of the packet-level validation for one prepared subset.
# Inside john-veins:5.3.1-sumo1.14-fedran with mounts:
#   /most  MoST scenario (ro)   /state  saved SUMO state dir (ro)   /out  subset dir (rw)
set -uo pipefail
set +u; source /opt/omnetpp/setenv -f >/dev/null; set -u
export HOME=/tmp
W=/tmp/val; rm -rf $W; mkdir -p $W; cd $W
cp /opt/fedran_transfer/omnetpp.ini /opt/fedran_transfer/config.xml /out/validation.ini /out/cohort.txt .
for f in /most/in/most.net.xml /most/in/route/*.xml /most/in/add/*.xml; do cp "$f" .; done
STATE=$(ls /state/most_state_*.xml.gz | head -1); cp "$STATE" .
BEGIN=$(python3 -c "import json;print(int(json.load(open('/out/manifest.json'))['window'][0]))")
END=$(python3 -c "import json;print(int(json.load(open('/out/manifest.json'))['window'][1]))")
python3 - "$BEGIN" "$END" "$(basename $STATE)" <<'PY'
import re, sys
begin, end, state = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
cfg = open("/most/most.sumocfg").read()
cfg = cfg.replace("in/route/", "").replace("in/add/", "").replace("in/", "")
cfg = re.sub(r'<begin value="[0-9.]+"/>', f'<begin value="{begin}"/>', cfg)
cfg = re.sub(r'<end value="[0-9.]+"/>', f'<end value="{end + 60}"/>', cfg)
for tag in ("output-prefix", "log"):
    cfg = re.sub(rf'<{tag} value="[^"]*"/>', '', cfg)
cfg = cfg.replace('<verbose value="true"/>', '')
cfg = cfg.replace("</input>", f'    <load-state value="{state}"/>\n    </input>')
cfg = cfg.replace("</output>", '    <fcd-output value="/out/veins_fcd.xml.gz"/>\n'
                  '        <device.fcd.period value="1"/>\n    </output>')
open("most.sumo.cfg", "w").write(cfg)
files = [n for v in re.findall(r'value="([^"]+\.xml(?:\.gz)?)"', cfg) for n in v.split(",")
         if not n.startswith("/")]
with open("most.launchd.xml", "w") as out:
    out.write('<?xml version="1.0"?>\n<launch>\n')
    for name in sorted(set(files)):
        out.write(f'  <copy file="{name}"/>\n')
    out.write('  <copy file="most.sumo.cfg" type="config"/>\n</launch>\n')
PY
python3 /opt/veins/bin/veins_launchd -c sumo -d -L /out/launchd.log </dev/null >/dev/null 2>&1
sleep 2
start=$(date +%s)
opp_run -l /opt/veins/src/veins -l /opt/fedran_transfer/fedran_transfer \
    -n /opt/veins/src/veins:/opt/fedran_transfer -u Cmdenv -c General omnetpp.ini \
    --result-dir=/out/omnet_results > /out/veins.log 2>&1
code=$?
echo "VEINS_EXIT_CODE=$code wall=$(( $(date +%s) - start ))s"
grep -E "<!>|rror" /out/veins.log | tail -3
