"""V2V contacts for the drift-discrimination study (docs/protocols/work3_drift_discrimination_plan.md).

Link model: 3GPP TR 37.885, Table 6.2.1-1, Urban V2V (as implemented in ns-3
ThreeGppV2vUrbanPropagationLossModel), 5.9 GHz, both antennas 1.5 m:
  same street   -> LOS with P = min(1, 1.05 exp(-0.0114 d)), else NLOSv
  other streets -> NLOS
  LOS   PL = 38.77 + 16.7 log10(d) + 18.2 log10(fc),               sigma_SF 3 dB
  NLOSv PL = LOS + A, A = max(0, lognormal(mean 9 + max(0, 15 log10 d - 41), std 4.5))
             (antennas 1.5 m below the 1.6 m blocker height: case 2)
  NLOS  PL = 36.85 + 30 log10(d) + 18.9 log10(fc),                 sigma_SF 4 dB
A link exists when the received power (23 dBm transmit, same as V2I) reaches the
lowest 802.11p sensitivity, -85 dBm. The exchanged payload is a 256-value update
sketch (~0.5 kB), far below one frame time at 3 Mb/s, so a link at the sample
instant counts as a contact. Median reach: ~77 m across streets (NLOS), ~580 m
same street behind vehicles (NLOSv), ~2 km same street with clear LOS (rare at
distance). Pairs beyond 1 km are not evaluated (same-street LOS probability
< 1e-5 there and NLOS/NLOSv reach is far shorter).

"Same street": SUMO edges of one OSM way share the id before '#'; vehicles inside
a junction (internal edge ':J_k') share a street only with vehicles in the same
junction.

One sample per learning round, at round start + round_s / 2. Draws use a numpy
generator keyed by (channel seed, "v2v", round) over pairs in sorted order, so
contacts are deterministic and independent across rounds (shadowing
decorrelation distance is 10-13 m; vehicles move ~50-150 m per round).

    python -m vehicular.v2v --config configs/vehicular/main_most_shared.json
writes <inputs>/contacts_v2v.parquet (round, a, b, distance_m, state, rx_dbm).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.spatial import cKDTree

from .config import input_path, save_json, sha256
from .most import load_main_config
from .schedule import keyed_seed

FC_GHZ, TX_DBM, SENSITIVITY_DBM, MAX_PAIR_M = 5.9, 23.0, -85.0, 1000.0
LOS, NLOSV, NLOS = 0, 1, 2


def street_key(road_id: str) -> str:
    if road_id.startswith(":"):
        return "J" + road_id[1:].rsplit("_", 1)[0]
    return road_id.split("#", 1)[0]


def p_los_same_street(d: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, 1.05 * np.exp(-0.0114 * d))


def received_dbm(d: np.ndarray, same_street: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized TR 37.885 urban V2V received power; draws in a fixed order."""
    d = np.maximum(d, 1.0)
    u_los, z_sf, z_block = rng.random(len(d)), rng.standard_normal(len(d)), rng.standard_normal(len(d))
    state = np.where(same_street, np.where(u_los < p_los_same_street(d), LOS, NLOSV), NLOS)
    pl_los = 38.77 + 16.7 * np.log10(d) + 18.2 * math.log10(FC_GHZ)
    pl_nlos = 36.85 + 30.0 * np.log10(d) + 18.9 * math.log10(FC_GHZ)
    mu_a = 9.0 + np.maximum(0.0, 15.0 * np.log10(d) - 41.0)
    sigma_a = 4.5
    s2 = np.log(sigma_a ** 2 / mu_a ** 2 + 1.0)
    extra = np.maximum(0.0, np.exp(np.log(mu_a ** 2 / np.sqrt(sigma_a ** 2 + mu_a ** 2)) + np.sqrt(s2) * z_block))
    pl = np.where(state == NLOS, pl_nlos, pl_los + np.where(state == NLOSV, extra, 0.0))
    sigma = np.where(state == NLOS, 4.0, 3.0)
    return TX_DBM - pl - sigma * z_sf, state


def round_contacts(ids: np.ndarray, xy: np.ndarray, streets: np.ndarray, seed: int, r: int) -> dict:
    """Contacts among the given vehicles at one sample instant."""
    order = np.argsort(ids)
    ids, xy, streets = ids[order], xy[order], streets[order]
    pairs = cKDTree(xy).query_pairs(MAX_PAIR_M, output_type="ndarray")
    if len(pairs) == 0:
        return {"a": [], "b": [], "distance_m": [], "state": [], "rx_dbm": []}
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    d = np.linalg.norm(xy[pairs[:, 0]] - xy[pairs[:, 1]], axis=1)
    rng = np.random.default_rng(keyed_seed(seed, "v2v", r) % 2**63)
    rx, state = received_dbm(d, streets[pairs[:, 0]] == streets[pairs[:, 1]], rng)
    ok = rx >= SENSITIVITY_DBM
    return {"a": ids[pairs[ok, 0]], "b": ids[pairs[ok, 1]], "distance_m": d[ok],
            "state": state[ok], "rx_dbm": rx[ok]}


def prepare(config_file: Path, out_dir: Path) -> dict:
    config, source = load_main_config(config_file)
    main = config["main"]
    parked = None
    if main.get("parked_inactive"):                       # parked cars are switched off: no V2V
        from .parking import load as load_parked
        parked = load_parked(source, main["parked_inactive"])
    inputs = input_path(source, config["output_dir"]) / "inputs"
    cohort = sorted(json.loads((inputs / "cohort.json").read_text())["vehicles"])
    round_s = float(main["learning"]["round_s"])
    t0, t1 = float(main["window"]["start_s"]), float(main["window"]["end_s"])
    rounds = int(math.ceil((t1 - t0) / round_s))
    sample = {float(math.floor(t0 + r * round_s + round_s / 2)): r for r in range(rounds)}
    table = pq.read_table(inputs / "traces.parquet", columns=["vehicle_id", "time_s", "x_m", "y_m", "road_id"],
                          filters=[("time_s", "in", list(sample))])
    table = table.filter(pc.is_in(table["vehicle_id"], value_set=pa.array(cohort)))
    seed = int(main["radio"]["channel_seed"])
    times = table["time_s"].to_numpy()
    vid = np.asarray(table["vehicle_id"].to_pylist(), dtype=object)
    xy = np.stack([table["x_m"].to_numpy(), table["y_m"].to_numpy()], axis=1)
    streets = np.asarray([street_key(r) for r in table["road_id"].to_pylist()], dtype=object)
    cols = {k: [] for k in ("round", "a", "b", "distance_m", "state", "rx_dbm")}
    counts = []
    active = (np.array([not parked(v, t) for v, t in zip(vid, times)], dtype=bool)
              if parked is not None else np.ones(len(vid), dtype=bool))
    for t, r in sorted(sample.items()):
        sel = (times == t) & active
        c = round_contacts(vid[sel].astype(str), xy[sel], streets[sel].astype(str), seed, r)
        n = len(c["a"])
        counts.append((int(sel.sum()), n))
        cols["round"].append(np.full(n, r, dtype=np.int32))
        for k in ("a", "b", "distance_m", "state", "rx_dbm"):
            cols[k].append(np.asarray(c[k]))
    out = pa.table({"round": pa.array(np.concatenate(cols["round"]), pa.int32()),
                    "a": pa.array(np.concatenate(cols["a"]).astype(str)),
                    "b": pa.array(np.concatenate(cols["b"]).astype(str)),
                    "distance_m": pa.array(np.concatenate(cols["distance_m"]).astype(np.float32)),
                    "state": pa.array(np.concatenate(cols["state"]).astype(np.int8)),
                    "rx_dbm": pa.array(np.concatenate(cols["rx_dbm"]).astype(np.float32))})
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"traffic{int(config['traffic']['seed'])}" + ("_moving" if parked is not None else "_all")
    path = out_dir / f"contacts_v2v_{tag}.parquet"
    pq.write_table(out, path)
    present = np.array([c[0] for c in counts]); contacts = np.array([c[1] for c in counts])
    state = out["state"].to_numpy(); dist = out["distance_m"].to_numpy()
    report = {"rounds": rounds, "contacts": int(len(out)), "sha256": sha256(path),
              "cohort_present_per_round": {"mean": float(present.mean()), "max": int(present.max())},
              "contacts_per_round": {"mean": float(contacts.mean()), "max": int(contacts.max())},
              "state_share": {name: float(np.mean(state == s)) for name, s in (("LOS", LOS), ("NLOSv", NLOSV), ("NLOS", NLOS))},
              "distance_m_quantiles": {q: float(np.quantile(dist, q)) for q in (0.1, 0.5, 0.9, 0.99)} if len(dist) else {}}
    save_json(out_dir / f"contacts_v2v_{tag}_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/work3/v2v"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.config, args.out_dir), indent=1))


if __name__ == "__main__":
    main()
