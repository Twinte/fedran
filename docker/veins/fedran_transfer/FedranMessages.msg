//
// Model-transfer messages for the packet-level validation (fedran M4).
//
import veins.modules.messages.BaseFrame1609_4;

namespace fedran;

// One fragment of a model payload. direction: 0 = upload (car->RSU), 1 = download (RSU->car).
packet ModelFragment extends veins::BaseFrame1609_4
{
    string transferId;
    int index;
    int total;
    int direction;
}

// Car -> RSU: request the missing fragments of a download.
// have[i] == '1' if fragment i is already held by the car.
packet DownloadRequest extends veins::BaseFrame1609_4
{
    string transferId;
    int total;
    double deadline;
    string have;
}
