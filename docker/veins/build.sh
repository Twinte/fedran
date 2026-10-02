#!/bin/bash
# Build the Veins validation image on galactus (run from anywhere).
# BuildKit containers on galactus have unreliable DNS, so the installation runs
# in a plain `docker run` container (working DNS) and is committed as an image.
set -e
cd "$(dirname "$0")"
mkdir -p wheels
# Host pip reaches PyPI; wheel for CPython 3.12 (ubuntu:24.04).
~/miniconda3/envs/fedran/bin/pip download --no-deps --only-binary=:all: \
    --python-version 3.12 --platform manylinux2014_x86_64 \
    eclipse-sumo==1.14.0 -d wheels
NAME=john-veins-build
docker rm -f "$NAME" 2>/dev/null || true
docker run --name "$NAME" -v "$PWD":/ctx:ro ubuntu:24.04 bash /ctx/install.sh
docker commit \
    --change 'ENV PATH=/opt/omnetpp/bin:/opt/pyenv/lib/python3.12/site-packages/sumo/bin:/opt/pyenv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin' \
    --change 'ENV SUMO_HOME=/opt/pyenv/lib/python3.12/site-packages/sumo' \
    --change 'WORKDIR /work' \
    "$NAME" john-veins:5.3.1-sumo1.14
docker rm "$NAME"
echo IMAGE_DONE
