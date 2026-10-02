import org.car2x.veins.modules.application.ieee80211p.DemoBaseApplLayer;
import org.car2x.veins.nodes.RSU;
import org.car2x.veins.nodes.Scenario;

// Vehicle application: one model download and one upload per round.
simple FedranCarApp extends DemoBaseApplLayer
{
    parameters:
        @class(fedran::FedranCarApp);
        double windowStart @unit(s);
        double roundLength @unit(s) = default(10s);
        double computeLatency @unit(s) = default(1s);
        double associationMemory @unit(s) = default(1s);
        int payloadBytes;
        int fragmentBytes = default(1500);
        double paceFactor = default(1.5);   // unused since credit-based flow control
        int flowWindow = default(4);
        string cohortFile;
}

// RSU application: beacons, upload sink into the shared registry, download server.
simple FedranRsuApp extends DemoBaseApplLayer
{
    parameters:
        @class(fedran::FedranRsuApp);
        int fragmentBytes = default(1500);
        double paceFactor = default(1.5);   // unused since credit-based flow control
        int flowWindow = default(4);
        double requestTimeout @unit(s) = default(1.5s);
        string outputFile = default("");
}

network FedranValidation extends Scenario
{
    parameters:
        int numRsu;
    submodules:
        rsu[numRsu]: RSU;
}
