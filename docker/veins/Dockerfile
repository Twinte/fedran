# Packet-level validation stack for the vehicular framework (M0/M4).
# OMNeT++ 6.1 (headless Cmdenv) + Veins 5.3.1 + SUMO 1.14.0 (MoST-validated).
# Compatibility under test: Veins 5.3.1 documents SUMO 1.22.0; MoST documents 1.14.0.
#
# PyPI is not reachable from galactus build containers, so the SUMO wheel is
# downloaded on the host into wheels/ (see build.sh) and installed offline.
# OMNeT++'s python/requirements.txt only serves result-analysis tooling and is
# not needed to build or run simulations, so it is skipped.
FROM ubuntu:24.04
SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential clang lld bison flex perl python3 python3-pip python3-venv \
        python3-dev libxml2-dev zlib1g-dev wget ca-certificates git pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/pyenv
ENV PATH=/opt/pyenv/bin:$PATH

WORKDIR /opt
RUN wget -q https://github.com/omnetpp/omnetpp/releases/download/omnetpp-6.1.0/omnetpp-6.1.0-linux-x86_64.tgz \
    && tar xzf omnetpp-6.1.0-linux-x86_64.tgz && rm omnetpp-6.1.0-linux-x86_64.tgz \
    && mv /opt/omnetpp-6.1* /opt/omnetpp
WORKDIR /opt/omnetpp
RUN source setenv -f \
    && ./configure WITH_QTENV=no WITH_OSG=no WITH_OSGEARTH=no \
    && make -j32 MODE=release
ENV PATH=/opt/omnetpp/bin:$PATH

WORKDIR /opt
RUN wget -q https://github.com/sommer/veins/archive/refs/tags/veins-5.3.1.tar.gz \
    && tar xzf veins-5.3.1.tar.gz && rm veins-5.3.1.tar.gz && mv /opt/veins-veins-5.3.1 /opt/veins
WORKDIR /opt/veins
RUN source /opt/omnetpp/setenv -f && ./configure && make -j32 MODE=release

COPY wheels /wheels
RUN pip install --no-index --no-deps /wheels/eclipse_sumo-1.14.0-*.whl
ENV SUMO_HOME=/opt/pyenv/lib/python3.12/site-packages/sumo
ENV PATH=$SUMO_HOME/bin:$PATH
WORKDIR /work
