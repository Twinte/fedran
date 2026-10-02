#pragma once

#include <deque>
#include <map>
#include <string>

#include "veins/modules/application/ieee80211p/DemoBaseApplLayer.h"
#include "veins/modules/mac/ieee80211p/Mac1609_4.h"

#include "FedranMessages_m.h"
#include "TransferCommon.h"

namespace fedran {

// RSU side: beacons for association, receives upload fragments into the shared
// regional-server registry, serves download requests round-robin.
// Veins' BaseModule already derives from cListener.
class FedranRsuApp : public veins::DemoBaseApplLayer {
public:
    void initialize(int stage) override;
    void finish() override;

protected:
    void onWSM(veins::BaseFrame1609_4* wsm) override;
    void handleSelfMsg(omnetpp::cMessage* msg) override;
    using veins::DemoBaseApplLayer::receiveSignal;
    void receiveSignal(omnetpp::cComponent* source, omnetpp::simsignal_t signal, omnetpp::cObject* obj,
                       omnetpp::cObject* details) override;
    void receiveSignal(omnetpp::cComponent* source, omnetpp::simsignal_t signal, bool value,
                       omnetpp::cObject* details) override;

private:
    struct Job {
        std::string transferId;
        int total = 0;
        double deadline = 0;
        std::vector<char> pending;  // 1 = car lacks it and not sent since last request
        int cursor = 0;
        omnetpp::simtime_t lastRequest;
        double power_dBm = -200;
    };
    void serveNext();
    bool active(const Job& job) const;

    std::map<veins::LAddress::L2Type, Job> jobs;  // one current download per car
    std::deque<veins::LAddress::L2Type> rotation;
    int fragmentBytes = 1500;
    double paceFactor = 1.5, requestTimeout = 1.5;
    int flowWindow = 4;   // frames handed to the MAC and not yet reported sent
    int outstanding = 0;
    std::string outputFile;
    veins::Mac1609_4* macModule = nullptr;
    omnetpp::cMessage* serveTimer = nullptr;
};

}  // namespace fedran
