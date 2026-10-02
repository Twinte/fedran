# Packet-level validation of the analytical transfer model (M4)

Status: **DRAFT — tolerances and subset rule must be confirmed by the author before any comparison output is inspected.** Prepared 2026-10-02 after the [compatibility test](../guides/veins_compatibility.md).

## Question

Does the analytical layer used by the main campaign (`vehicular/radio.py` + `events.replay_transfers_indexed`) predict which model transfers complete by their round deadline, and when, closely enough to support the paper's communication claims?

## What is matched on both sides

| Element | Value |
|---|---|
| Traffic | MoST b29b2f6, SUMO 1.14.0, seed 42; state saved at 07:00 (25,200 s) with RNG state and loaded by both sides |
| Window | 07:00–07:15 (90 rounds of 10 s) |
| RSUs | nominal deployment (300 m grid snapped to roads), restricted to the region of interest |
| Payload | the main-campaign model payload (SmallCNN state bytes) per transfer |
| Round contract | download starts at round start `s`, upload at `s + 1 s`, deadline `s + 10 s`; every cohort car present in the region at `s` does one download and one upload (full participation) |
| Propagation | deterministic UMi-Street Canyon LOS path loss on both sides: analytical `32.4 + 21 log10(d3D) + 20 log10(5.9)`; Veins `SimplePathlossModel` with alpha = 2.1 (identical within 0.05 dB). No shadowing and no NLOS on either side |
| Link budget | 23 dBm transmit power, noise floor -95 dBm (-174 dBm/Hz + 70 dB + 9 dB NF), RSU antenna 6 m, car antenna 1.5 m, 10 MHz at 5.89 GHz |

## What differs (what the check measures)

| Analytical layer | Veins 5.3.1 (patched) |
|---|---|
| Fluid service at `min(link rate, RSU capacity / users)` | IEEE 802.11p EDCA MAC, 1,500-byte fragments, unicast with ACKs and retries |
| Link rate = 0.6 x Shannon, capped at 27 Mb/s, zero below 2 dB SNR | Link adaptation: the sender picks the highest 802.11p MCS whose receiver-sensitivity threshold is met by the last measured SNR |
| Best-rate RSU at every event boundary | Car associates with the strongest RSU beacon heard within the last second |
| RSU shared capacity 12 Mb/s | Emerges from contention |

The comparison therefore tests the MAC/service abstraction and the rate mapping under a deterministic channel. It does **not** validate the stochastic channel (shadowing, NLOS) of the main campaign; that limitation must be stated alongside any acceptance.

## Region of interest

A 1.5 km x 1.5 km square whose position maximizes cohort vehicle-seconds in 07:00–07:15 in the analytical trace (traffic criterion only; no learning or communication outcome is used). In Veins, `roiRects` instantiates cars only inside the square; on the analytical side contacts are restricted to intervals when the car is inside the square, so leaving the region ends service on both sides.

## Outcomes

Per transfer (car, round, direction): completed by deadline (yes/no), completion time, bytes delivered. Aggregates: completion share per direction, per-round count of completed uploads per RSU region.

## Proposed tolerances (author to confirm or replace before inspection)

1. Completion share differs by at most **10 percentage points**, uploads and downloads separately.
2. Per-transfer agreement on completed/not completed of at least **80 %**.
3. For transfers completed on both sides, median ratio of completion latency (analytical / Veins) within **[0.67, 1.5]**.

## Decision rule (declared in advance)

- All tolerances met: the analytical layer is accepted for the main campaign, with the deterministic-channel limitation stated.
- Otherwise: recalibrate only the rate-mapping parameters (`eta`, `snr_min_db`, RSU capacity) on a separate calibration subset (a different region of interest, same window), re-check once on the original subset, and report both. If the re-check fails, the paper restricts its communication claim to the analytical model and reports the measured discrepancy.
