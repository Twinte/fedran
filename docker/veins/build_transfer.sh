#!/bin/bash
# Compile the fedran transfer module against Veins inside the parkfix image and
# commit the result as john-veins:5.3.1-sumo1.14-fedran.
set -e
cd "$(dirname "$0")"
NAME=john-veins-fedran-build
docker rm -f "$NAME" 2>/dev/null || true
docker run --name "$NAME" -v "$PWD":/ctx:ro john-veins:5.3.1-sumo1.14-parkfix bash -c '
  set -e
  set +u; source /opt/omnetpp/setenv -f >/dev/null; set -u
  rm -rf /opt/fedran_transfer && cp -r /ctx/fedran_transfer /opt/fedran_transfer && cd /opt/fedran_transfer
  opp_makemake -f --deep --make-so -o fedran_transfer -O out -DVEINS_IMPORT \
      -I/opt/veins/src -L/opt/veins/src -lveins
  make -j16 MODE=release
  ls -la /opt/fedran_transfer/*.so'
docker commit "$NAME" john-veins:5.3.1-sumo1.14-fedran >/dev/null
docker rm "$NAME" >/dev/null
echo BUILD_OK
