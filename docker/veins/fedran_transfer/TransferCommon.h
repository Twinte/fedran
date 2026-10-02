// Shared pieces of the fedran packet-level transfer validation.
#pragma once

#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "veins/modules/utility/ConstsPhy.h"
#include <omnetpp.h>

namespace fedran {

// IEEE 802.11-2016 receiver minimum sensitivity, 10 MHz channel (dBm), with the
// corresponding OFDM data rate. Highest rate whose sensitivity is met is used.
struct McsEntry {
    double sensitivity_dBm;
    uint64_t rate_bps;
};
inline const std::vector<McsEntry>& mcsTable()
{
    static const std::vector<McsEntry> table = {
        {-85, 3000000}, {-84, 4500000}, {-82, 6000000}, {-80, 9000000},
        {-77, 12000000}, {-73, 18000000}, {-69, 24000000}, {-68, 27000000}};
    return table;
}
inline uint64_t rateForPower(double recvPower_dBm)
{
    uint64_t best = 0;
    for (const auto& e : mcsTable())
        if (recvPower_dBm >= e.sensitivity_dBm) best = e.rate_bps;
    return best;
}

// Estimated channel occupancy of one unicast data frame + ACK under EDCA
// (10 MHz OFDM: 40 us preamble/PLCP, SIFS 32 us, AIFS(AC_BE) ~ 71 us, mean
// backoff CWmin=15 -> 7.5 x 13 us). Used only to pace the application so the
// MAC queue stays short; actual timing comes from the MAC.
inline omnetpp::simtime_t frameSlot(int payloadBytes, uint64_t rate_bps)
{
    const double header_bits = (24 + 4 + 8) * 8.0;  // MAC header + FCS + LLC/WSMP approx.
    const double data_s = (payloadBytes * 8.0 + header_bits) / double(rate_bps);
    const double ack_s = 40e-6 + (14 * 8.0) / 6e6;
    return omnetpp::SimTime(40e-6 + data_s + 32e-6 + ack_s + 71e-6 + 97.5e-6);
}

struct TransferRecord {
    std::string transferId;
    std::string vehicle;
    int round = -1;
    int direction = 0;  // 0 upload, 1 download
    double start = 0, deadline = 0;
    int total = 0;
    std::vector<char> have;
    int received = 0;
    double completedAt = -1;  // < 0: not completed (by deadline)
    void mark(int index, double now)
    {
        if (index < 0 || index >= total || have[index]) return;
        have[index] = 1;
        ++received;
        if (received == total && completedAt < 0 && now <= deadline) completedAt = now;
    }
};

// Process-wide registry: the "regional server" view shared by all RSUs, and
// the record of every attempted transfer (written once at the end).
inline std::map<std::string, TransferRecord>& registry()
{
    static std::map<std::string, TransferRecord> records;
    return records;
}

inline TransferRecord& openRecord(const std::string& id, const std::string& vehicle, int round,
                                  int direction, double start, double deadline, int total)
{
    auto& reg = registry();
    auto it = reg.find(id);
    if (it == reg.end()) {
        TransferRecord r;
        r.transferId = id;
        r.vehicle = vehicle;
        r.round = round;
        r.direction = direction;
        r.start = start;
        r.deadline = deadline;
        r.total = total;
        r.have.assign(total, 0);
        it = reg.emplace(id, std::move(r)).first;
    }
    return it->second;
}

inline void writeRegistry(const std::string& path, int fragmentBytes)
{
    std::ofstream out(path);
    out << "transfer_id,vehicle,round,direction,start_s,deadline_s,fragments,received,bytes_delivered,completed,completed_at_s\n";
    for (const auto& kv : registry()) {
        const auto& r = kv.second;
        out << r.transferId << ',' << r.vehicle << ',' << r.round << ','
            << (r.direction == 0 ? "upload" : "download") << ',' << r.start << ',' << r.deadline << ','
            << r.total << ',' << r.received << ',' << (long long) r.received * fragmentBytes << ','
            << (r.completedAt >= 0 ? 1 : 0) << ',' << r.completedAt << '\n';
    }
}

}  // namespace fedran
