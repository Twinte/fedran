"""Block-level summaries of main vehicular runs (reads saved artifacts only).

Unit of aggregation: run = (assignment, training seed, configuration), split
by crossing direction. Crossings inside a run share regional models and are
not independent replications. Eligible transitions at horizon h: evaluated,
not censored, and still in the destination region at h.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def run_rows(run_dir: Path) -> list[dict]:
    with (run_dir / "transitions.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def summarize(root: Path, distances: dict, horizons: list[int]) -> list[dict]:
    lookup = {(p["source"].removesuffix("_train"), p["destination"].removesuffix("_train")): p
              for p in distances["pairs"]}
    out = []
    for manifest_file in sorted(root.glob("*/seed*/*/manifest.json")):
        run_dir = manifest_file.parent
        manifest = json.loads(manifest_file.read_text())
        rows = [r for r in run_rows(run_dir) if r.get("status") == "evaluated"]
        groups = defaultdict(list)
        for row in rows:
            groups[(row["source_region"], row["destination_region"],
                    row["source_domain"], row["destination_domain"])].append(row)
        for (src, dst, src_dom, dst_dom), items in sorted(groups.items()):
            pair = lookup.get((src_dom, dst_dom), {})
            for h in horizons:
                key = f"h{h}"
                eligible = [r for r in items if not r[key].get("censored")
                            and r[key].get("still_in_destination")]
                if not eligible:
                    continue
                def mean(values):
                    values = list(values)
                    return statistics.fmean(values) if values else None
                out.append({
                    "assignment": run_dir.parent.parent.name,
                    "seed": run_dir.parent.name.removeprefix("seed"),
                    "configuration": run_dir.name,
                    "direction": f"{src}->{dst}", "source_domain": src_dom,
                    "destination_domain": dst_dom, "horizon_s": h,
                    "n_transitions": len(eligible),
                    "n_vehicles": len({r["vehicle"] for r in eligible}),
                    "retention_loss_pp": mean(r[key]["source_retention_loss_pp"] for r in eligible),
                    "retention_loss_macro_pp": mean(
                        100 * (r["source_before"]["macro_accuracy"] - r[key]["source_after"]["macro_accuracy"])
                        for r in eligible),
                    "adaptation_pp": mean(r[key]["destination_adaptation_pp"] for r in eligible),
                    "arrival_accuracy": mean(r["destination_arrival"]["accuracy"] for r in eligible),
                    "source_before_accuracy": mean(r["source_before"]["accuracy"] for r in eligible),
                    "local_updates": mean(r[key]["local_updates"] for r in eligible),
                    "incorporations": mean(r[key]["incorporations"] for r in eligible),
                    "label_tv": pair.get("label_tv"), "resnet_mmd": pair.get("resnet_mmd"),
                    "pooled_rgb_mmd": pair.get("pooled_rgb_mmd"),
                    "uploads_ok_share": (manifest["log"]["uploads_ok"] /
                                         max(1, manifest["log"]["uploads_ok"] + manifest["log"]["uploads_failed"])),
                })
    return out


def paired(rows: list[dict], treatment: str, reference: str, field: str) -> list[dict]:
    index = {(r["assignment"], r["seed"], r["direction"], r["horizon_s"], r["configuration"]): r
             for r in rows}
    result = []
    for (a, s, d, h, c), row in index.items():
        if c != treatment:
            continue
        ref = index.get((a, s, d, h, reference))
        if ref and row[field] is not None and ref[field] is not None:
            result.append({"assignment": a, "seed": s, "direction": d, "horizon_s": h,
                           "contrast": f"{treatment}-{reference}", "field": field,
                           "value": row[field] - ref[field]})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--distances", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--horizons", type=int, nargs="+", default=[30, 60, 120])
    args = parser.parse_args()
    rows = summarize(args.runs, json.loads(args.distances.read_text()), args.horizons)
    args.output.mkdir(parents=True, exist_ok=True)
    if rows:
        with (args.output / "run_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    contrasts = []
    for treatment in ("full_ideal", "full_nominal", "full_sparse", "partial_nominal"):
        for field in ("retention_loss_pp", "adaptation_pp"):
            contrasts += paired(rows, treatment, "local", field)
    contrasts += paired(rows, "partial_replay_nominal", "partial_nominal", "retention_loss_pp")
    (args.output / "paired_contrasts.json").write_text(json.dumps(contrasts, indent=1))
    print(f"{len(rows)} run-direction-horizon rows; {len(contrasts)} paired contrasts")


if __name__ == "__main__":
    main()
