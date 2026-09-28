"""Audit completed diagnostic artifacts and report paired retention/adaptation effects."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from pilot.run import save_json
from .core import paired_effect, interaction
from .run import checked_complete, csv_write, group_key


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def analyze(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    c = manifest["config"]
    checks, summaries = [], []
    def check(name, value):
        checks.append({"check": name, "passed": bool(value)})
        if not value:
            raise RuntimeError(f"Audit failed: {name}")
    def near(a, b):
        return bool(np.isclose(a, b, rtol=0, atol=1e-7))
    horizons = sorted(set([1, c["rounds"]] + ([10] if c["rounds"] >= 10 else [])))
    for seed in c["seeds"]:
        for condition in c["conditions"]:
            name = group_key(seed, condition)
            directory = root / "groups" / name
            check(name + ": complete artifact checksums", checked_complete(directory))
            rows = read_csv(directory / "metrics.csv")
            index = {(float(r["alpha"]), int(r["round"]), r["stage"], int(r["test_region"])): r for r in rows}
            check(name + ": unique metric grid", len(index) == len(rows) == len(c["alphas"])*2*(1+3*c["rounds"]))
            check(name + ": finite metrics", all(np.isfinite(float(r[k])) for r in rows
                                                   for k in ("accuracy", "macro_accuracy", "loss")))
            check(name + ": valid accuracy range", all(0 <= float(r[k]) <= 1.000001 for r in rows
                                                    for k in ("accuracy", "macro_accuracy")))
            def value(alpha, round_number, stage, region, metric="accuracy"):
                return float(index[alpha, round_number, stage, region][metric])
            broadcasts = {(int(r["round"]), int(r["test_region"])): r
                          for r in read_csv(directory / "broadcast_metrics.csv")}
            budget = read_csv(directory / "budget.csv")
            bindex = {(float(r["alpha"]), int(r["round"])): r for r in budget}
            check(name + ": unique budget grid", len(budget) == len(bindex) == len(c["alphas"])*c["rounds"])
            with np.load(directory / "samples.npz") as z:
                resident, focal, probe = z["resident"], z["focal"], z["probe"]
            check(name + ": resident and focal schedules",
                  resident.shape == (c["rounds"], 9, c["samples_per_round"]) and
                  focal.shape == (c["rounds"], c["samples_per_round"]) and
                  not set(resident.ravel()) & set(focal.ravel()))
            check(name + ": probe separated from encountered training samples",
                  not set(probe) & (set(resident.ravel()) | set(focal.ravel())))
            for r in range(1, c["rounds"]+1):
                import hashlib
                digest = hashlib.sha256(focal[r-1].tobytes()).hexdigest()
                check(f"{name}: shared broadcast/sampling round {r}",
                      len({bindex[a, r]["broadcast_sha256"] for a in c["alphas"]}) == 1 and
                      all(bindex[a, r]["sample_sha256"] == digest for a in c["alphas"]))
                check(f"{name}: training budget round {r}", all(
                    int(bindex[a, r]["examples"]) == c["samples_per_round"] and
                    int(bindex[a, r]["optimizer_steps"]) == c["samples_per_round"]//c["batch_size"]
                    for a in c["alphas"]))
                for reg in (0, 1):
                    for metric in ("accuracy", "loss", "macro_accuracy"):
                        check(f"{name}: alpha endpoints {r}/{reg}/{metric}",
                            near(value(0., r, "post", reg, metric), value(0., r, "local", reg, metric)) and
                            near(value(1., r, "post", reg, metric), float(broadcasts[r, reg][metric])))
                        check(f"{name}: pre/post continuity {r}/{reg}/{metric}", all(
                            near(value(a, r, "pre", reg, metric),
                                 value(a, r-1, "post" if r > 1 else "arrival", reg, metric))
                            for a in c["alphas"]))
            for alpha in c["alphas"]:
                check(f"{name}: common source and arrival alpha {alpha}", all(
                    near(value(alpha, 0, "arrival", reg, metric), value(0., 0, "arrival", reg, metric))
                    for reg in (0, 1) for metric in ("accuracy", "loss", "macro_accuracy")))
                for h in horizons:
                    source_pre = 100*value(alpha, 0, "arrival", 0)
                    summaries.append({"seed": seed, "condition": condition, "alpha": alpha, "horizon": h,
                        "source_pre_accuracy_pct": source_pre,
                        "arrival_destination_accuracy_pct": 100*value(alpha, 0, "arrival", 1),
                        "source_end_accuracy_pct": 100*value(alpha, h, "post", 0),
                        "retention_loss_pp": source_pre - 100*value(alpha, h, "post", 0),
                        "destination_end_accuracy_pct": 100*value(alpha, h, "post", 1)})
            factorial = read_csv(directory / "first_round_factorial.csv")
            check(name + ": factorial grid", len(factorial) == 2*len(c["alphas"]))
            for row in factorial:
                a, reg = float(row["alpha"]), int(row["test_region"])
                values = [float(row[k]) for k in ("neither_loss", "local_only_loss", "mixing_only_loss", "both_loss")]
                check(f"{name}: factorial contrast {a}/{reg}", near(interaction(*values), float(row["interaction_loss"])))
                if a == 0:
                    check(f"{name}: zero mixing interaction {reg}", near(float(row["interaction_loss"]), 0))
                if a == 1:
                    check(f"{name}: replacement ignores local update {reg}", near(values[2], values[3]))
            recorded = json.loads((directory / "checks.json").read_text())
            check(name + ": recorded state invariants", all(recorded[k] for k in (
                "source_unchanged", "broadcasts_unchanged", "resident_focal_ids_disjoint", "probe_training_disjoint"))
                and all(r["endpoint_exact"] for r in recorded["endpoints"]))
    lookup = {(r["seed"], r["condition"], r["alpha"], r["horizon"]): r for r in summaries}
    for row in summaries:
        s, cond, a, h = (row[k] for k in ("seed", "condition", "alpha", "horizon"))
        local = lookup[s, cond, 0., h]
        cost, gain = paired_effect(row["retention_loss_pp"], row["destination_end_accuracy_pct"],
                                  local["retention_loss_pp"], local["destination_end_accuracy_pct"])
        stay, stay_local = lookup[s, "stay", a, h], lookup[s, "stay", 0., h]
        stationary_cost = stay["retention_loss_pp"] - stay_local["retention_loss_pp"]
        row.update(additional_retention_cost_pp=cost, destination_benefit_pp=gain,
                   stationary_adjusted_cost_pp=cost-stationary_cost,
                   excess_retention_loss_pp=row["retention_loss_pp"]-stay["retention_loss_pp"])
    grouped = defaultdict(list)
    for row in summaries:
        grouped[row["condition"], row["alpha"], row["horizon"]].append(row)
    measures = ("additional_retention_cost_pp", "destination_benefit_pp", "stationary_adjusted_cost_pp",
                "retention_loss_pp", "excess_retention_loss_pp", "source_end_accuracy_pct",
                "destination_end_accuracy_pct")
    aggregate = []
    for (condition, alpha, horizon), members in grouped.items():
        row = {"condition": condition, "alpha": alpha, "horizon": horizon, "n_seeds": len(members)}
        for metric in measures:
            values = [r[metric] for r in members]
            row[metric + "_mean"] = float(np.mean(values))
            row[metric + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        aggregate.append(row)
    output = root / "analysis"
    output.mkdir(exist_ok=True)
    csv_write(output / "paired_results.csv", summaries)
    csv_write(output / "aggregate.csv", aggregate)
    save_json(output / "checks.json", {"passed": len(checks), "failed": 0, "checks": checks})
    plot(output, aggregate, c)
    report(output, aggregate, c, len(checks), root)
    print(f"ANALYSIS {output}\nCHECKS {len(checks)}/{len(checks)} passed")
    return summaries, aggregate


def plot(output, aggregate, c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(c["conditions"])
    fig, axes = plt.subplots((n+2)//3, 3, figsize=(13, 3.7*((n+2)//3)), squeeze=False)
    for ax, condition in zip(axes.flat, c["conditions"]):
        rows = sorted([r for r in aggregate if r["condition"] == condition and r["horizon"] == c["rounds"]],
                      key=lambda r: r["alpha"])
        x = [r["destination_benefit_pp_mean"] for r in rows]
        y = [r["additional_retention_cost_pp_mean"] for r in rows]
        ax.plot(x, y, "o-", linewidth=1)
        if len(c["seeds"]) > 1:
            ax.errorbar(x, y, xerr=[r["destination_benefit_pp_sd"] for r in rows],
                        yerr=[r["additional_retention_cost_pp_sd"] for r in rows],
                        fmt="none", alpha=.4, capsize=2)
        for r, xx, yy in zip(rows, x, y):
            ax.annotate(f"α={r['alpha']:g}", (xx, yy), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.axhline(0, color="gray", linewidth=.6)
        ax.axvline(0, color="gray", linewidth=.6)
        ax.set_title(condition)
        ax.set_xlabel("Destination benefit vs local (pp)")
        ax.set_ylabel("Additional source retention cost (pp)")
        ax.grid(alpha=.15)
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    title = "SMOKE TEST — no scientific conclusions" if c.get("smoke") else "Fixed-broadcast diagnostic: mean ± seed SD (not confidence intervals)"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output / "tradeoff.png", dpi=180)
    plt.close(fig)


def report(output, aggregate, c, checks, root):
    smoke = bool(c.get("smoke"))
    lines = ["# " + ("Diagnostic smoke test" if smoke else "Regional incorporation diagnostic"),
        "", f"Artifact: {root.name}. Horizon: {c['rounds']} rounds. Seeds: {c['seeds']}.",
        "", "**Smoke output verifies execution only; do not interpret effects scientifically.**" if smoke else
        "**Exploratory, reused seed blocks. SD is descriptive; no significance or generalization claim.**",
        "", f"All {checks} artifact and comparison checks passed.",
        "", "Positive C means more source knowledge lost than local adaptation; positive G means better destination accuracy.",
        "C-adjusted subtracts the stationary incorporation cost. It is distinct from the direct intervention effect C.",
        "", "| Condition | Alpha | C: additional retention cost (pp) | G: destination benefit (pp) | C-adjusted (pp) |",
        "|---|---:|---:|---:|---:|"]
    def fmt(row, metric):
        mean, sd = row[metric+"_mean"], row[metric+"_sd"]
        return f"{mean:.2f}" if sd is None else f"{mean:.2f} ± {sd:.2f}"
    for row in aggregate:
        if row["horizon"] == c["rounds"]:
            lines.append(f"| {row['condition']} | {row['alpha']:g} | "
                f"{fmt(row, 'additional_retention_cost_pp')} | {fmt(row, 'destination_benefit_pp')} | "
                f"{fmt(row, 'stationary_adjusted_cost_pp')} |")
    lines += ["", "![Trade-off](tradeoff.png)", "", "## Scope and artifacts", "",
        "- Resident models evolve but are identical across vehicle alpha branches; focal feedback is excluded.",
        "- Alpha 1 is complete model replacement, so post-mixing results equal the resident broadcast.",
        "- Noise, blur and label shift are not matched in severity or task difficulty.",
        "- Features use privileged held-out validation probes, not a deployed replay archive.",
        "- No predictor is fitted and no SPOT reproduction is claimed.",
        "- paired_results.csv contains seed-level contrasts at each reporting horizon.",
        "- aggregate.csv contains paired means and sample SD; checks.json contains the audit.",
        "- Each group retains full stage curves, broadcasts, sample IDs, budgets, probe features and first-round interaction results.",
        "", "The next assessment should inspect all seed curves and the simpler destination-model-quality explanation",
        "before designing prediction validation or expanding to coupled collaboration."]
    (output / "report.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    args = parser.parse_args()
    analyze(args.artifact)


if __name__ == "__main__":
    main()
