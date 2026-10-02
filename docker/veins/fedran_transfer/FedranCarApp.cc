#include "FedranCarApp.h"

#include <cmath>
#include <fstream>
#include <unordered_set>

#include "veins/base/phyLayer/PhyToMacControlInfo.h"
#include "veins/base/utils/FindModule.h"
#include "veins/modules/phy/DeciderResult80211.h"

using namespace omnetpp;
using namespace veins;

namespace fedran {

Define_Module(FedranCarApp);

namespace {
const std::unordered_set<std::string>& cohortSet(const std::string& path)
{
    static std::unordered_set<std::string> ids;
    static bool loaded = false;
    if (!loaded) {
        std::ifstream in(path);
        if (!in) throw cRuntimeError("Cannot read cohort file %s", path.c_str());
        std::string line;
        while (std::getline(in, line))
            if (!line.empty()) ids.insert(line);
        loaded = true;
    }
    return ids;
}
}  // namespace

void FedranCarApp::initialize(int stage)
{
    DemoBaseApplLayer::initialize(stage);
    if (stage != 0) return;
    windowStart = par("windowStart").doubleValue();
    roundLength = par("roundLength").doubleValue();
    computeLatency = par("computeLatency").doubleValue();
    associationMemory = par("associationMemory").doubleValue();
    payloadBytes = par("payloadBytes");
    fragmentBytes = par("fragmentBytes");
    paceFactor = par("paceFactor").doubleValue();
    fragments = (payloadBytes + fragmentBytes - 1) / fragmentBytes;

    vehicleId = mobility->getExternalId();
    cohort = cohortSet(par("cohortFile").stdstringValue()).count(vehicleId) > 0;

    macModule = FindModule<Mac1609_4*>::findSubModule(getParentModule());
    if (!macModule) throw cRuntimeError("No Mac1609_4 found");
    macModule->subscribe(Mac1609_4::sigRetriesExceeded, this);
    macModule->subscribe(Mac1609_4::sigSentPacket, this);
    flowWindow = par("flowWindow");

    roundTimer = new cMessage("round");
    uploadStart = new cMessage("uploadStart");
    uploadTimer = new cMessage("uploadPace");
    requestTimer = new cMessage("downloadRequest");
    if (cohort) {
        // Next round boundary at or after now (vehicles enter mid-round).
        double now = simTime().dbl();
        double k = std::max(0.0, std::ceil((now - windowStart) / roundLength - 1e-9));
        scheduleAt(windowStart + k * roundLength, roundTimer);
    }
}

void FedranCarApp::finish()
{
    if (macModule) {
        macModule->unsubscribe(Mac1609_4::sigRetriesExceeded, this);
        macModule->unsubscribe(Mac1609_4::sigSentPacket, this);
    }
    for (auto* m : {roundTimer, uploadStart, uploadTimer, requestTimer}) cancelAndDelete(m);
    roundTimer = uploadStart = uploadTimer = requestTimer = nullptr;
    DemoBaseApplLayer::finish();
}

bool FedranCarApp::bestRsu(LAddress::L2Type& mac, double& power) const
{
    bool found = false;
    for (const auto& kv : rsus) {
        if (simTime() - kv.second.at > associationMemory) continue;
        if (!found || kv.second.power_dBm > power || (kv.second.power_dBm == power && kv.first < mac)) {
            mac = kv.first;
            power = kv.second.power_dBm;
            found = true;
        }
    }
    return found;
}

void FedranCarApp::onBSM(DemoSafetyMessage* bsm)
{
    // Only RSUs beacon in this configuration.
    auto* info = check_and_cast<PhyToMacControlInfo*>(bsm->getControlInfo());
    auto* res = check_and_cast<DeciderResult80211*>(info->getDeciderResult());
    rsus[info->getSourceAddress()] = Heard{res->getRecvPower_dBm(), simTime()};
}

void FedranCarApp::startRound()
{
    round = int(std::lround((simTime().dbl() - windowStart) / roundLength));
    double start = simTime().dbl();
    deadline = start + roundLength;
    std::string prefix = vehicleId + ":" + std::to_string(round);
    downloadId = prefix + ":down";
    uploadId = prefix + ":up";
    // Attempts are recorded whether or not an RSU is currently heard.
    openRecord(downloadId, vehicleId, round, 1, start, deadline, fragments);
    openRecord(uploadId, vehicleId, round, 0, start + computeLatency, deadline, fragments);
    uploadPending.assign(fragments, 1);
    uploadCursor = 0;
    fullPassAt = -1;
    cancelEvent(uploadTimer);
    cancelEvent(requestTimer);
    cancelEvent(uploadStart);
    sendDownloadRequest();
    scheduleAt(start + computeLatency, uploadStart);
}

void FedranCarApp::sendDownloadRequest()
{
    auto& rec = registry().at(downloadId);
    if (rec.received == rec.total || simTime().dbl() >= deadline) return;
    LAddress::L2Type rsu;
    double power;
    if (bestRsu(rsu, power) && rateForPower(power) > 0) {
        auto* req = new DownloadRequest("downloadRequest");
        populateWSM(req, rsu);
        req->setTransferId(downloadId.c_str());
        req->setTotal(rec.total);
        req->setDeadline(deadline);
        std::string have(rec.total, '0');
        for (int i = 0; i < rec.total; ++i)
            if (rec.have[i]) have[i] = '1';
        req->setHave(have.c_str());
        req->setByteLength(32 + rec.total / 8);
        macModule->setMCS(getMCS(rateForPower(power), BANDWIDTH_11P));
        sendDown(req);
        ++outstanding;
    }
    // Re-request every second (handover or losses) until complete or deadline.
    if (simTime() + 1.0 < deadline) scheduleAt(simTime() + 1.0, requestTimer);
}

void FedranCarApp::sendNextUploadFragment()
{
    auto& rec = registry().at(uploadId);
    if (rec.received == rec.total || simTime().dbl() >= deadline) return;
    if (outstanding >= flowWindow) return;   // resumed by the next sigSentPacket
    LAddress::L2Type rsu;
    double power;
    uint64_t rate = 0;
    if (bestRsu(rsu, power)) rate = rateForPower(power);
    if (rate == 0) {
        // No usable RSU now: poll again shortly (no transmission).
        scheduleAt(simTime() + 0.05, uploadTimer);
        return;
    }
    // Next fragment still pending (cyclic), skipping fragments the server holds.
    int index = -1;
    for (int step = 0; step < fragments; ++step) {
        int i = (uploadCursor + step) % fragments;
        if (uploadPending[i] && !rec.have[i]) {
            index = i;
            break;
        }
    }
    if (index < 0) {
        // Everything sent once. Frames may still be in flight in the MAC queue,
        // so wait 0.5 s before re-sending what the server still lacks.
        if (fullPassAt < 0) fullPassAt = simTime().dbl();
        if (simTime().dbl() - fullPassAt >= 0.5) {
            for (int i = 0; i < fragments; ++i)
                if (!rec.have[i]) uploadPending[i] = 1;
            fullPassAt = -1;
        }
        scheduleAt(simTime() + 0.05, uploadTimer);
        return;
    }
    uploadPending[index] = 0;
    uploadCursor = (index + 1) % fragments;
    auto* frag = new ModelFragment("upFrag");
    populateWSM(frag, rsu);
    frag->setTransferId(uploadId.c_str());
    frag->setIndex(index);
    frag->setTotal(fragments);
    frag->setDirection(0);
    frag->setByteLength(fragmentBytes);
    macModule->setMCS(getMCS(rate, BANDWIDTH_11P));
    sendDown(frag);
    ++outstanding;
    // Fill the window immediately; further sends are clocked by sigSentPacket.
    if (outstanding < flowWindow && !uploadTimer->isScheduled()) scheduleAt(simTime(), uploadTimer);
}

void FedranCarApp::onWSM(BaseFrame1609_4* wsm)
{
    if (auto* frag = dynamic_cast<ModelFragment*>(wsm)) {
        if (frag->getDirection() != 1 || downloadId != frag->getTransferId()) return;
        registry().at(downloadId).mark(frag->getIndex(), simTime().dbl());
    }
}

void FedranCarApp::handleSelfMsg(cMessage* msg)
{
    if (msg == roundTimer) {
        startRound();
        scheduleAt(simTime() + roundLength, roundTimer);
    }
    else if (msg == uploadStart || msg == uploadTimer) {
        sendNextUploadFragment();
    }
    else if (msg == requestTimer) {
        sendDownloadRequest();
    }
    else {
        DemoBaseApplLayer::handleSelfMsg(msg);
    }
}

void FedranCarApp::receiveSignal(cComponent* source, simsignal_t signal, cObject* obj, cObject* details)
{
    if (signal != Mac1609_4::sigRetriesExceeded) {
        DemoBaseApplLayer::receiveSignal(source, signal, obj, details);
        return;
    }
    if (auto* frag = dynamic_cast<ModelFragment*>(obj)) {
        if (frag->getDirection() == 0 && uploadId == frag->getTransferId())
            uploadPending[frag->getIndex()] = 1;  // lost after retries: resend
    }
}

void FedranCarApp::receiveSignal(cComponent*, simsignal_t signal, bool, cObject*)
{
    if (signal != Mac1609_4::sigSentPacket) return;   // only bool signal subscribed
    if (outstanding > 0) --outstanding;
    if (!uploadId.empty() && simTime().dbl() < deadline && simTime().dbl() >= deadline - roundLength + computeLatency
        && !uploadTimer->isScheduled())
        scheduleAt(simTime(), uploadTimer);
}

}  // namespace fedran
