"""Analytical V2I link model and RSU deployment for the main scenario (M2).

Sources of the declared parameters (all overridable in config):
* Carrier 5.9 GHz, 10 MHz channel: ITS-G5 / IEEE 802.11p.
* Path loss, LOS probability and shadow fading: 3GPP TR 38.901 UMi-Street
  Canyon (Table 7.4.1-1, 7.4.2-1), the model TR 37.885 uses for V2X.
* UE transmit power 23 dBm and noise figure 9 dB: TR 37.885 evaluation
  assumptions.
Explicit modelling assumptions (NOT sourced; to be checked against the
packet-level comparison in M4): Shannon efficiency `eta`, minimum SNR
`snr_min_db`, PHY cap `max_rate_bps`, shadowing/LOS redraw period
`fading_block_s`, and RSU antenna height.

Exogenous randomness (LOS state, shadowing) is drawn from a keyed hash of
(channel seed, vehicle, RSU, fading block), never from execution order.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RadioParams:
    carrier_ghz: float = 5.9
    bandwidth_hz: float = 10e6
    tx_power_dbm: float = 23.0
    noise_figure_db: float = 9.0
    rsu_height_m: float = 6.0
    ue_height_m: float = 1.5
    eta: float = 0.6
    snr_min_db: float = 2.0
    max_rate_bps: float = 27e6
    fading_block_s: float = 5.0
    max_range_m: float = 800.0
    # Deterministic variant for the packet-level comparison (M4): always LOS,
    # no shadow fading. The main campaign keeps the stochastic defaults.
    los_only: bool = False
    shadowing: bool = True
    # Rate mapping: "shannon" = eta x Shannon (original); "mcs" = IEEE 802.11p
    # MCS rate reachable at the received power (10 MHz receiver sensitivities)
    # times the MAC efficiency T_data / (T_data + mac_overhead_s) for a frame of
    # frame_bytes (link-level calibration against Veins, option C).
    rate_model: str = "shannon"
    mac_overhead_s: float = 3.0e-4
    frame_bytes: int = 1536

    def noise_dbm(self) -> float:
        return -174.0 + 10 * math.log10(self.bandwidth_hz) + self.noise_figure_db


def _unit(seed: int, *parts: object) -> float:
    digest = hashlib.sha256("|".join(map(str, (seed, *parts))).encode()).digest()
    return (int.from_bytes(digest[:8], "big") + 0.5) / 2**64


def _normal(seed: int, *parts: object) -> float:
    # Box-Muller from two keyed uniforms: deterministic, order-independent.
    u1, u2 = _unit(seed, *parts, "n1"), _unit(seed, *parts, "n2")
    return math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


def los_probability(d2d: float) -> float:
    """TR 38.901 UMi-Street Canyon LOS probability."""
    if d2d <= 18:
        return 1.0
    return 18 / d2d + math.exp(-d2d / 36) * (1 - 18 / d2d)


def path_loss_db(d2d: float, los: bool, p: RadioParams) -> float:
    d3d = math.hypot(max(d2d, 1.0), p.rsu_height_m - p.ue_height_m)
    pl_los = 32.4 + 21 * math.log10(d3d) + 20 * math.log10(p.carrier_ghz)
    if los:
        return pl_los
    pl_nlos = (35.3 * math.log10(d3d) + 22.4 + 21.3 * math.log10(p.carrier_ghz)
               - 0.3 * (p.ue_height_m - 1.5))
    return max(pl_los, pl_nlos)


# IEEE 802.11-2016 receiver minimum sensitivity, 10 MHz channel (dBm) -> rate.
MCS_SENSITIVITY = ((-85, 3e6), (-84, 4.5e6), (-82, 6e6), (-80, 9e6),
                   (-77, 12e6), (-73, 18e6), (-69, 24e6), (-68, 27e6))


def mcs_effective_rate(received_dbm: float, p: RadioParams) -> float:
    rate = 0.0
    for sensitivity, mcs_rate in MCS_SENSITIVITY:
        if received_dbm >= sensitivity:
            rate = mcs_rate
    if rate == 0.0:
        return 0.0
    data_s = p.frame_bytes * 8 / rate
    return rate * data_s / (data_s + p.mac_overhead_s)


def link_rate_bps(d2d: float, p: RadioParams, *, seed: int, vehicle: str,
                  rsu: str, time_s: float) -> float:
    if d2d > p.max_range_m:
        return 0.0
    block = math.floor(time_s / p.fading_block_s)
    los = p.los_only or _unit(seed, "los", vehicle, rsu, block) < los_probability(d2d)
    sigma = 4.0 if los else 7.82
    shadow = sigma * _normal(seed, "sf", vehicle, rsu, block) if p.shadowing else 0.0
    received_dbm = p.tx_power_dbm - path_loss_db(d2d, los, p) - shadow
    if p.rate_model == "mcs":
        return mcs_effective_rate(received_dbm, p)
    if p.rate_model != "shannon":
        raise ValueError(f"Unknown rate_model {p.rate_model}")
    snr_db = received_dbm - p.noise_dbm()
    if snr_db < p.snr_min_db:
        return 0.0
    rate = p.eta * p.bandwidth_hz * math.log2(1 + 10 ** (snr_db / 10))
    return min(rate, p.max_rate_bps)


def place_rsus(road_points: np.ndarray, spacing_m: float) -> dict[str, tuple[float, float]]:
    """Square-grid deployment snapped to the nearest road sample point.

    `road_points` is an (N,2) array of points on drivable roads. Grid nodes
    with no road point within spacing/2 are skipped; snapped duplicates merge.
    """
    if spacing_m <= 0 or len(road_points) == 0:
        raise ValueError("Need positive spacing and road points")
    xmin, ymin = road_points.min(axis=0)
    xmax, ymax = road_points.max(axis=0)
    rsus: dict[str, tuple[float, float]] = {}
    seen = set()
    def centres(low: float, high: float) -> np.ndarray:
        count = max(1, math.ceil((high - low) / spacing_m))
        return low + spacing_m * (np.arange(count) + 0.5)
    gx, gy = centres(xmin, xmax), centres(ymin, ymax)
    for i, x in enumerate(gx):
        for j, y in enumerate(gy):
            d = np.hypot(road_points[:, 0] - x, road_points[:, 1] - y)
            k = int(np.argmin(d))
            if d[k] > spacing_m / 2:
                continue
            snapped = (round(float(road_points[k, 0]), 1), round(float(road_points[k, 1]), 1))
            if snapped in seen:
                continue
            seen.add(snapped)
            rsus[f"rsu_{i:03d}_{j:03d}"] = snapped
    if not rsus:
        raise ValueError("No RSU placed")
    return rsus
