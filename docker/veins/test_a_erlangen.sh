#!/bin/bash
# Compatibility test A: stock Veins 5.3.1 example (Erlangen) driven by SUMO 1.14.0
# through TraCI, headless (Cmdenv), 200 s simulated. Runs inside the image.
set -uo pipefail
set +u; source /opt/omnetpp/setenv -f >/dev/null; set -u
echo "SUMO: $(sumo --version | head -1)"
echo "missing libs: $(ldd $(command -v sumo) | grep 'not found' || echo none)"
cp -r /opt/veins/examples/veins /tmp/erlangen && cd /tmp/erlangen
# Official route: veins_launchd starts one SUMO per simulation (headless 'sumo').
python3 /opt/veins/bin/veins_launchd -vv -c sumo -d -L /tmp/launchd.log
sleep 2
/opt/veins/bin/veins_run -u Cmdenv -c Default --sim-time-limit=200s \
    --cmdenv-express-mode=true --cmdenv-status-frequency=30s \
    > /tmp/veins_erlangen.log 2>&1
code=$?
grep -E "Simulation time limit|Calling finish|<!>|Error|error|Event #" /tmp/veins_erlangen.log | tail -12
echo "--- launchd log:"; grep -iE "version|error|sumo" /tmp/launchd.log | tail -6
echo "--- result files:"; ls results 2>/dev/null | head
echo "VEINS_EXIT_CODE=$code"
