"""Analyze saved pilot artifacts only; never import or rerun training."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def first_recovery(values, reference, margin, consecutive):
    for start in range(len(values) - consecutive + 1):
        if all(v >= reference - margin for v in values[start:start + consecutive]):
            return start
    return None


def summarize_branch(directory, c):
    raw = read_rows(directory / "metrics.csv")
    reference = json.loads((directory / "reference.json").read_text())
    done = json.loads((directory / "complete.json").read_text())
    result = []
    trajectories = []
    for vehicle in done["focal_vehicles"]:
        origin = 0 if vehicle == 0 else 1
        dest = origin if done["condition"]["name"] == "stay" else 1 - origin
        rows = [r for r in raw if int(r["vehicle"]) == vehicle]
        index = {(r["phase"], int(r["round"]), r["stage"], int(r["test_region"])): r for r in rows}

        def acc(phase, r, stage, region):
            return float(index[(phase, r, stage, region)]["accuracy"])

        pre = acc("destination", 0, "arrival", origin)
        hd, hr = c["destination_rounds"], c["return_rounds"]
        retention = [pre - acc("destination", r, "post", origin) for r in range(1, hd + 1)]
        arrival = acc("destination", 0, "arrival", dest)
        target = reference["warmup"][f"origin_{dest}_test_{dest}"]["accuracy"]
        recovery_curve = [acc("return", 0, "arrival", origin)] + [acc("return", r, "post", origin) for r in range(1, hr + 1)]
        recovered = first_recovery(recovery_curve, pre, c["recovery_margin_pp"] / 100,
                                   c["recovery_consecutive_rounds"])
        local_effect = [acc("destination", r, "pre", origin) - acc("destination", r, "local", origin)
                        for r in range(1, hd + 1)]
        merge_effect = [acc("destination", r, "local", origin) - acc("destination", r, "post", origin)
                        for r in range(1, hd + 1)]
        row = {"seed": done["seed"], "condition": done["condition"]["name"],
               "family": done["condition"]["family"], "level": done["condition"]["level"],
               "mode": done["mode"], "vehicle": vehicle, "direction": f"{origin}_to_{dest}",
               "primary": vehicle == 0, "noise_std": reference["calibration"]["noise_std"],
               "label_tv": reference["calibration"]["label_tv"],
               "pooled_rgb_mmd": reference["calibration"]["pooled_rgb_mmd"],
               "source_pre_accuracy_pct": pre * 100, "arrival_accuracy_pct": arrival * 100,
               "destination_reference_accuracy_pct": target * 100,
               "destination_end_accuracy_pct": acc("destination", hd, "post", dest) * 100,
               "destination_mean_accuracy_pct": 100 * np.mean([acc("destination", r, "post", dest) for r in range(1, hd + 1)]),
               "retention_loss_end_pp": retention[-1] * 100,
               "retention_loss_mean_pp": float(np.mean(retention)) * 100,
               "peak_forgetting_end_pp": 100 * (max([pre] + [acc("destination", r, "post", origin) for r in range(1, hd + 1)]) - acc("destination", hd, "post", origin)),
               "return_arrival_accuracy_pct": recovery_curve[0] * 100,
               "return_end_accuracy_pct": recovery_curve[-1] * 100,
               "recovery_round": recovered, "recovery_censored": recovered is None,
               "local_retention_change_sum_pp": float(np.sum(local_effect)) * 100,
               "merge_retention_change_sum_pp": float(np.sum(merge_effect)) * 100,
               "runtime_seconds": done["seconds"]}
        result.append(row)
        for phase, rounds in [("destination", hd), ("return", hr)]:
            for r in range(rounds + 1):
                stage = "arrival" if r == 0 else "post"
                trajectories.append({"seed": done["seed"], "condition": row["condition"], "mode": row["mode"],
                                     "vehicle": vehicle, "phase": phase, "round": r,
                                     "source_accuracy_pct": acc(phase, r, stage, origin) * 100,
                                     "destination_accuracy_pct": acc(phase, r, stage, dest) * 100})
    return result, trajectories


def analyze(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    c = manifest["config"]
    summaries, trajectories = [], []
    for completed in sorted(root.glob("seed_*/*/*/complete.json")):
        rows, curves = summarize_branch(completed.parent, c)
        summaries.extend(rows)
        trajectories.extend(curves)
    if not summaries:
        raise ValueError("No completed branches")
    primary = [r for r in summaries if r["primary"]]
    metrics = ["source_pre_accuracy_pct", "arrival_accuracy_pct", "destination_end_accuracy_pct",
               "retention_loss_end_pp", "retention_loss_mean_pp", "return_end_accuracy_pct"]
    aggregate = []
    for condition, mode in sorted({(r["condition"], r["mode"]) for r in primary}):
        rows = [r for r in primary if r["condition"] == condition and r["mode"] == mode]
        item = {"condition": condition, "mode": mode, "n_seeds": len(rows)}
        for metric in metrics:
            values = np.array([r[metric] for r in rows])
            item[metric + "_mean"] = float(values.mean())
            item[metric + "_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        aggregate.append(item)
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    write_csv(output / "per_run.csv", summaries)
    write_csv(output / "aggregate.csv", aggregate)
    write_csv(output / "trajectories.csv", trajectories)
    # Pairing removes variation in the shared pre-departure checkpoint.
    paired = []
    lookup = {(r["seed"], r["condition"], r["mode"]): r for r in primary}
    for r in primary:
        stay = lookup.get((r["seed"], "stay", r["mode"]))
        if stay:
            paired.append({"seed": r["seed"], "condition": r["condition"], "mode": r["mode"],
                           "retention_loss_excess_over_stay_pp": r["retention_loss_end_pp"] - stay["retention_loss_end_pp"]})
    write_csv(output / "paired_vs_stay.csv", paired)
    checks = []
    expected = (8 if c["name"] == "smoke-only" else len(c["seeds"]) * 16)
    checks.append({"check": "all_planned_branches_complete", "passed": len(primary) == expected,
                   "detail": f"{len(primary)}/{expected}"})
    for seed in sorted({r["seed"] for r in primary}):
        pre = [r["source_pre_accuracy_pct"] for r in primary if r["seed"] == seed]
        checks.append({"check": f"seed_{seed}_shared_source_checkpoint", "passed": max(pre) - min(pre) < 1e-5,
                       "detail": max(pre) - min(pre)})
        for mode in ["local", "regional"]:
            stay = lookup.get((seed, "stay", mode))
            move = lookup.get((seed, "move_unchanged", mode))
            if stay and move:
                delta = abs(stay["retention_loss_end_pp"] - move["retention_loss_end_pp"])
                checks.append({"check": f"seed_{seed}_{mode}_unchanged_control", "passed": delta < 1e-4, "detail": delta})
    for r in primary:
        residual = abs(r["local_retention_change_sum_pp"] + r["merge_retention_change_sum_pp"] - r["retention_loss_end_pp"])
        if residual > 1e-4:
            checks.append({"check": "update_stage_telescoping", "passed": False, "detail": str(r)})
    (output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for col, family in enumerate(["noise", "label"]):
        xkey = "noise_std" if family == "noise" else "label_tv"
        for mode, color in [("local", "tab:blue"), ("regional", "tab:orange")]:
            selected = [r for r in primary if r["mode"] == mode and (r["family"] == family or r["condition"] == "move_unchanged")]
            for axis, metric, title in [(axes[0, col], "retention_loss_end_pp", "Retention loss after B"),
                                       (axes[1, col], "destination_end_accuracy_pct", "Destination accuracy after B")]:
                points = []
                for x in sorted({r[xkey] for r in selected}):
                    values = np.array([r[metric] for r in selected if r[xkey] == x])
                    points.append((x, values.mean(), values.std(ddof=1) if len(values) > 1 else 0))
                    axis.scatter([x]*len(values), values, s=20, color=color, alpha=.4)
                if points:
                    x, mean, sd = np.array(points).T
                    axis.errorbar(x, mean, yerr=sd, marker="o", label=mode, color=color, capsize=3)
                axis.set(title=f"{family}: {title}", xlabel=xkey, ylabel="percentage points" if "retention" in metric else "accuracy (%)")
                axis.grid(alpha=.2)
        axes[0, col].legend()
    fig.suptitle("Pilot: A → B → A; individual seeds and mean ± SD (not confidence intervals)")
    fig.savefig(output / "severity_response.png", dpi=180)
    fig.savefig(output / "severity_response.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for row, condition in enumerate(["noise_high", "label_high"]):
        for col, metric in enumerate(["source_accuracy_pct", "destination_accuracy_pct"]):
            ax = axes[row, col]
            for mode in ["local", "regional"]:
                selected = [r for r in trajectories if r["vehicle"] == 0 and r["condition"] == condition and r["mode"] == mode]
                points = {}
                for r in selected:
                    x = r["round"] + (c["destination_rounds"] if r["phase"] == "return" else 0)
                    points.setdefault(x, []).append(r[metric])
                if points:
                    x = sorted(points)
                    ax.plot(x, [np.mean(points[t]) for t in x], label=mode)
            ax.axvline(c["destination_rounds"], color="gray", linestyle="--", label="return to A")
            ax.set(title=f"{condition}: {metric}", xlabel="rounds since departure", ylabel="accuracy (%)")
            ax.legend()
            ax.grid(alpha=.2)
    fig.savefig(output / "transition_curves.png", dpi=180)
    plt.close(fig)
    lines = ["# Pilot results", "", f"Completed branches: {len(primary)}/{expected}.",
             "Primary direction: A to B to A. Reverse-moving vehicles are retained in per_run.csv but are not independent replicates.",
             "", "Means ± sample SD across seeds; descriptive pilot results, not significance or equivalence claims.", "",
             "| Condition | Adaptation | Seeds | Arrival B (%) | End B (%) | Retention loss (pp) |",
             "|---|---|---:|---:|---:|---:|"]
    for r in aggregate:
        fmt = lambda k: f"{r[k+'_mean']:.2f} ± {r[k+'_sd']:.2f}"
        lines.append(f"| {r['condition']} | {r['mode']} | {r['n_seeds']} | {fmt('arrival_accuracy_pct')} | {fmt('destination_end_accuracy_pct')} | {fmt('retention_loss_end_pp')} |")
    lines += ["", "## Validation checks", ""]
    for check in checks:
        lines.append(f"- {'PASS' if check['passed'] else 'FAIL'} {check['check']}: {check['detail']}")
    lines += ["", "## Interpretation limits", "",
              "- Shared regional warmup precedes both adaptation arms. Local denotes no further collaboration after departure.",
              "- Appearance severity is additive Gaussian noise on [0,1] images, clipped to [0,1]; pooled RGB MMD is a descriptive proxy.",
              "- The label-prior TV is exact for the constructed distribution; test accuracy is class-weighted to that prior.",
              "- Both regions reuse a common underlying training-image population; validation/test identities are disjoint from training.",
              "- Destination warmup models are finite-budget references, not optimal oracles. There is no joint-training oracle in this pilot.",
              "- Full participation, synchronous regional averaging, no replay, no communication failures, no traffic simulator.",
              "- This is a controlled regional-learning baseline, not a reproduction of the full C²FL protocol.",
              "- Pilot completion does not authorize or launch the full experimental campaign."]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Report: {output / 'report.md'}")
    print(f"Checks passed: {sum(x['passed'] for x in checks)}/{len(checks)}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    analyze(parser.parse_args().directory)
