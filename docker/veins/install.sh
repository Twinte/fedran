#!/bin/bash
# Installs OMNeT++ 6.1 (headless) + Veins 5.3.1 + SUMO 1.14.0 inside ubuntu:24.04.
# Executed by build.sh in a plain `docker run` container (BuildKit containers on
# galactus have unreliable DNS), then committed as an image.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
for attempt in 1 2 3 4 5; do apt-get update && break; sleep 10; done
apt-get install -y --no-install-recommends \
    build-essential clang lld bison flex perl python3 python3-pip python3-venv \
    python3-dev libxml2-dev zlib1g-dev wget ca-certificates git pkg-config \
    libx11-6 libxext6 libxrender1 libxft2 libfontconfig1 libgl1 libglu1-mesa \
    libxcursor1 libxrandr2 libxi6 libxfixes3
# ^ X11/GL runtime libraries: the eclipse-sumo 1.14.0 binaries link them even headless.
rm -rf /var/lib/apt/lists/*
python3 -m venv /opt/pyenv
export PATH=/opt/pyenv/bin:$PATH

cd /opt
wget -q https://github.com/omnetpp/omnetpp/releases/download/omnetpp-6.1.0/omnetpp-6.1.0-linux-x86_64.tgz
tar xzf omnetpp-6.1.0-linux-x86_64.tgz && rm omnetpp-6.1.0-linux-x86_64.tgz
mv /opt/omnetpp-6.1* /opt/omnetpp
cd /opt/omnetpp
# configure in 6.1 refuses to run without its Python tooling modules.
pip install --no-cache-dir --retries 10 --timeout 60 -r python/requirements.txt
# OMNeT++ 6.1 imports pkg_resources, which newer setuptools removed.
pip install --no-cache-dir --retries 10 --timeout 60 "setuptools<70"
set +u                       # OMNeT++ setenv reads unset variables
source setenv -f
set -u
./configure WITH_QTENV=no WITH_OSG=no WITH_OSGEARTH=no
make -j32 MODE=release

cd /opt
wget -q https://github.com/sommer/veins/archive/refs/tags/veins-5.3.1.tar.gz
tar xzf veins-5.3.1.tar.gz && rm veins-5.3.1.tar.gz && mv /opt/veins-veins-5.3.1 /opt/veins
cd /opt/veins
./configure
make -j32 MODE=release

pip install --no-index --no-deps /ctx/wheels/eclipse_sumo-1.14.0-*.whl
echo INSTALL_DONE
