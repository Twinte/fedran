#pragma once

#include <set>
#include <string>

#include "veins/modules/application/ieee80211p/DemoBaseApplLayer.h"
#include "veins/modules/mac/ieee80211p/Mac1609_4.h"
#include "veins/modules/mobility/traci/TraCIMobility.h"

#include "FedranMessages_m.h"
#include "TransferCommon.h"

namespace fedran {

// Vehicle side: per round, one model download (requested from the strongest
// RSU) and one model upload (fragments unicast to the strongest RSU).
// Veins' BaseModule already derives from cListener.
class FedranCarApp : public veins::DemoBaseApplLayer {
public:
    void initialize(int stage) override;
    void finish() override;

protected:
    void onBSM(veins::DemoSafetyMessage* bsm) override;
    void onWSM(veins::BaseFrame1609_4* wsm) override;
    void handleSelfMsg(omnetpp::cMessage* msg) override;
    using veins::DemoBaseApplLayer::receiveSignal;
    void receiveSignal(omnetpp::cComponent* source, omnetpp::simsignal_t signal, omnetpp::cObject* obj,
                       omnetpp::cObject* details) override;
    // Credit-based flow control: the MAC emits sigSentPacket (bool) per transmitted frame.
    void receiveSignal(omnetpp::cComponent* source, omnetpp::simsignal_t signal, bool value,
                       omnetpp::cObject* details) override;

private:
    void startRound();
    void sendNextUploadFragment();
    void sendDownloadRequest();
    bool bestRsu(veins::LAddress::L2Type& mac, double& power) const;

    struct Heard {
        double power_dBm;
        omnetpp::simtime_t at;
    };
    std::map<veins::LAddress::L2Type, Heard> rsus;

    std::string vehicleId;
    bool cohort = false;
    double windowStart = 0, roundLength = 10, computeLatency = 1, associationMemory = 1;
    int payloadBytes = 0, fragmentBytes = 1500, fragments = 0;
    double paceFactor = 1.5;

    int round = -1;
    double deadline = 0;
    std::string uploadId, downloadId;
    std::vector<char> uploadPending;  // 1 = still to (re)send
    int uploadCursor = 0;
    double fullPassAt = -1;
    int flowWindow = 4;   // frames handed to the MAC and not yet reported sent
    int outstanding = 0;

    veins::Mac1609_4* macModule = nullptr;
    omnetpp::cMessage* roundTimer = nullptr;
    omnetpp::cMessage* uploadStart = nullptr;
    omnetpp::cMessage* uploadTimer = nullptr;
    omnetpp::cMessage* requestTimer = nullptr;
};

}  // namespace fedran
