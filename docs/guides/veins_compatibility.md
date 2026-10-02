# Veins / OMNeT++ compatibility test with MoST and SUMO 1.14.0 (M0)

Run 2026-10-02 on galactus. Question: can the packet-level stack documented for Veins 5.3.1 (with SUMO 1.22.0) drive the MoST scenario on the SUMO version MoST was validated with (1.14.0)?

**Answer: yes, with four declared adaptations.** This establishes compatibility only; the matched-trace communication comparison of M4 has not been run.

## Image

`john-veins:5.3.1-sumo1.14-parkfix` built by [docker/veins/build.sh](../../docker/veins/build.sh) + [install.sh](../../docker/veins/install.sh), then patched by [patch_parking_null.py](../../docker/veins/patch_parking_null.py). OMNeT++ 6.1 (headless Cmdenv), Veins 5.3.1, eclipse-sumo 1.14.0. Notes:

- BuildKit containers on galactus have unreliable DNS and `--network=host` is not permitted (userns remap), so installation runs in a plain `docker run` container and is committed.
- OMNeT++ 6.1 `configure` needs its Python tooling; `setuptools<70` is pinned because 6.1 imports `pkg_resources`.
- The SUMO 1.14.0 wheel links X11/GL libraries even for headless `sumo`; they are installed.

## Results

| Test | Script | Result |
|---|---|---|
| A: Veins Erlangen example on SUMO 1.14.0 | [test_a_erlangen.sh](../../docker/veins/test_a_erlangen.sh) | 200 s, 15,933 events, exit 0: TraCI between Veins 5.3.1 and SUMO 1.14.0 works |
| Clock offset (Erlangen, SUMO begin 0 vs 100 s) | [test_offset.sh](../../docker/veins/test_offset.sh) | 50 vs 16 nodes; a non-zero SUMO begin breaks node handling |
| B: MoST from 07:00, passenger vTypes only, 300 s | [test_b_most.sh](../../docker/veins/test_b_most.sh) | 347 car nodes, no other vTypes, exit 0, 60 s wall |
| B with 802.11p beacons, 60 s | same, `BEACONS=true` | 65 car nodes; 1,846 BSMs sent, 6,708 received, 26,282 lost to SNIR; 14 s wall |

## Required adaptations (to carry into M4)

1. **Clock alignment.** Veins 5.3.1 assumes SUMO time equals OMNeT++ time. MoST starts at 14,400 s; the test connects at the window start (`*.manager.connectAt = 25200s`, `firstStepAt = 25200.25s`) — OMNeT++ skips the empty interval at no cost — and sets `updateInterval = 0.25s` to match MoST's step length.
2. **Veins patch.** Upstream 5.3.1 dereferences the managed module in the parking start/end branches without the null check used for arrivals and teleports; with filtered vTypes (`moduleType "... *=0"`) a parking non-client vehicle segfaults. The patch adds `if (!mod) continue;` to both branches. This is a modification of the validated tool and must be reported.
3. **No traffic-light modules** (`trafficLightModuleType = ""`): the example's traffic-light app crashes in its destructor and is not needed.
4. **No obstacle shadowing**: the example's `SimpleObstacleShadowing` requires building polygons, which are not used; only path loss remains.

## Not yet addressed

- **Traffic warm-up:** the test starts SUMO cold at 07:00 (65–347 cars). The main window needs the network state reached from 04:00, e.g. via SUMO `--save-state` at 25,200 s and `--load-state` in the Veins launch configuration.
- **Radio model mismatch:** the example uses free-space path loss (`alpha = 2`) and its own 802.11p decider, not the TR 38.901 UMi model of the analytical layer. The M4 comparison needs matched propagation assumptions or an explicit statement of the difference.
- **Transfer application:** the example app sends beacons, not model-sized uploads/downloads with deadlines. The M4 comparison needs an application that reproduces the analytical transfer contract (payload, RSU association, round deadlines).
- **Cost:** with free-space propagation every node hears every other across the map, so cost grows quadratically with node count; a warmed peak-hour network will be much heavier than these cold-start tests.
