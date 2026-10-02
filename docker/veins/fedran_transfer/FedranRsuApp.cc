#include "FedranRsuApp.h"

#include <algorithm>

#include "veins/base/phyLayer/PhyToMacControlInfo.h"
#include "veins/base/utils/FindModule.h"
#include "veins/modules/phy/DeciderResult80211.h"

using namespace omnetpp;
using namespace veins;

namespace fedran {

Define_Module(FedranRsuApp);

void FedranRsuApp::initialize(int stage)
{
    DemoBaseApplLayer::initialize(stage);
    if (stage != 0) return;
    fragmentBytes = par("fragmentBytes");
    paceFactor = par("paceFactor").doubleValue();
    requestTimeout = par("requestTimeout").doubleValue();
    outputFile = par("outputFile").stdstringValue();
    macModule = FindModule<Mac1609_4*>::findSubModule(getParentModule());
    if (!macModule) throw cRuntimeError("No Mac1609_4 found");
    macModule->subscribe(Mac1609_4::sigRetriesExceeded, this);
    macModule->subscribe(Mac1609_4::sigSentPacket, this);
    flowWindow = par("flowWindow");
    serveTimer = new cMessage("serve");
}

void FedranRsuApp::finish()
{
    if (macModule) {
        macModule->unsubscribe(Mac1609_4::sigRetriesExceeded, this);
        macModule->unsubscribe(Mac1609_4::sigSentPacket, this);
    }
    cancelAndDelete(serveTimer);
    serveTimer = nullptr;
    // RSU 0 writes the process-wide registry once.
    if (getParentModule()->getIndex() == 0 && !outputFile.empty()) writeRegistry(outputFile, fragmentBytes);
    DemoBaseApplLayer::finish();
}

bool FedranRsuApp::active(const Job& job) const
{
    if (simTime().dbl() >= job.deadline || simTime() - job.lastRequest > requestTimeout) return false;
    return std::find(job.pending.begin(), job.pending.end(), 1) != job.pending.end();
}

void FedranRsuApp::onWSM(BaseFrame1609_4* wsm)
{
    auto* info = check_and_cast<PhyToMacControlInfo*>(wsm->getControlInfo());
    if (auto* frag = dynamic_cast<ModelFragment*>(wsm)) {
        if (frag->getDirection() != 0) return;
        auto it = registry().find(frag->getTransferId());
        if (it != registry().end()) it->second.mark(frag->getIndex(), simTime().dbl());
        return;
    }
    if (auto* req = dynamic_cast<DownloadRequest*>(wsm)) {
        auto car = info->getSourceAddress();
        auto& job = jobs[car];
        if (job.transferId != req->getTransferId()) {
            job = Job();
            job.transferId = req->getTransferId();
            job.total = req->getTotal();
            job.deadline = req->getDeadline();
            job.pending.assign(job.total, 0);
        }
        std::string have = req->getHave();
        for (int i = 0; i < job.total && i < (int) have.size(); ++i) job.pending[i] = have[i] == '0';
        job.lastRequest = simTime();
        job.power_dBm = check_and_cast<DeciderResult80211*>(info->getDeciderResult())->getRecvPower_dBm();
        if (std::find(rotation.begin(), rotation.end(), car) == rotation.end()) rotation.push_back(car);
        if (!serveTimer->isScheduled()) scheduleAt(simTime(), serveTimer);
    }
}

void FedranRsuApp::serveNext()
{
    if (outstanding >= flowWindow) return;   // resumed by the next sigSentPacket
    // Round-robin over cars with an active download.
    for (size_t tries = 0; tries < rotation.size(); ++tries) {
        auto car = rotation.front();
        rotation.pop_front();
        auto it = jobs.find(car);
        if (it == jobs.end()) continue;
        Job& job = it->second;
        if (!active(job)) {
            if (simTime().dbl() >= job.deadline) jobs.erase(it);
            else rotation.push_back(car);  // may become active again on a new request
            continue;
        }
        rotation.push_back(car);
        uint64_t rate = rateForPower(job.power_dBm);
        if (rate == 0) continue;
        int index = -1;
        for (int step = 0; step < job.total; ++step) {
            int i = (job.cursor + step) % job.total;
            if (job.pending[i]) {
                index = i;
                break;
            }
        }
        if (index < 0) continue;
        job.pending[index] = 0;
        job.cursor = (index + 1) % job.total;
        auto* frag = new ModelFragment("downFrag");
        populateWSM(frag, car);
        frag->setTransferId(job.transferId.c_str());
        frag->setIndex(index);
        frag->setTotal(job.total);
        frag->setDirection(1);
        frag->setByteLength(fragmentBytes);
        macModule->setMCS(getMCS(rate, BANDWIDTH_11P));
        sendDown(frag);
        ++outstanding;
        if (outstanding < flowWindow && !serveTimer->isScheduled()) scheduleAt(simTime(), serveTimer);
        return;
    }
    // Nothing to send now; requests re-arm the timer. Poll while jobs remain.
    if (!jobs.empty()) scheduleAt(simTime() + 0.05, serveTimer);
}

void FedranRsuApp::handleSelfMsg(cMessage* msg)
{
    if (msg == serveTimer) serveNext();
    else DemoBaseApplLayer::handleSelfMsg(msg);
}

void FedranRsuApp::receiveSignal(cComponent* source, simsignal_t signal, cObject* obj, cObject* details)
{
    if (signal != Mac1609_4::sigRetriesExceeded) {
        DemoBaseApplLayer::receiveSignal(source, signal, obj, details);
        return;
    }
    if (auto* frag = dynamic_cast<ModelFragment*>(obj)) {
        if (frag->getDirection() != 1) return;
        auto car = frag->getRecipientAddress();
        auto it = jobs.find(car);
        if (it != jobs.end() && it->second.transferId == frag->getTransferId()) it->second.pending[frag->getIndex()] = 1;
    }
}

void FedranRsuApp::receiveSignal(cComponent*, simsignal_t signal, bool, cObject*)
{
    if (signal != Mac1609_4::sigSentPacket) return;   // only bool signal subscribed
    // Beacons also trigger this signal; the counter only floors at zero, and the
    // bounded MAC queue absorbs the resulting small over-submission.
    if (outstanding > 0) --outstanding;
    if (!jobs.empty() && !serveTimer->isScheduled()) scheduleAt(simTime(), serveTimer);
}

}  // namespace fedran
