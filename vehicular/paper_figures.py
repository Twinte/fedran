"""Paper figures from finished outputs (no new runs).

    python -m vehicular.paper_figures --out artifacts/vehicular/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from .zones import CITY, HIGHWAY, RESIDENTIAL, load_network

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#d9d8d4"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]      # categorical slots 1-5, fixed order
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
COL_W = 3.45

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
                     "ytick.labelcolor": INK2, "axes.labelcolor": INK, "legend.frameon": False})


def save(fig, out: Path, name: str) -> None:
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("saved", name)


def scenario(root: Path, out: Path) -> None:
    inputs = root / "artifacts/vehicular/main_most/inputs"
    _, shapes = load_network(root / ".vendor/MoSTScenario/scenario/in/most.net.xml")
    rsus = json.loads((inputs / "rsus_nominal.json").read_text())["rsus"]
    visits = pq.read_table(inputs / "visits.parquet").to_pylist()
    cohort = set(json.loads((inputs / "cohort.json").read_text())["vehicles"])
    crossings = {}
    for v in visits:
        if v["vehicle_id"] in cohort and v["previous_region"] in (CITY, RESIDENTIAL) and v["region_id"] in (CITY, RESIDENTIAL):
            crossings.setdefault(v["vehicle_id"], []).append(v)
    vehicle = sorted(crossings, key=lambda k: (-len(crossings[k]), k))[0]   # most crossings, deterministic
    t = pq.read_table(inputs / "traces.parquet", columns=["vehicle_id", "time_s", "x_m", "y_m"],
                      filters=[("vehicle_id", "=", vehicle)])
    t = t.sort_by("time_s")
    xs, ys, ts = (np.array(t.column(c).to_pylist()) for c in ("x_m", "y_m", "time_s"))
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    colour = {CITY: SERIES[0], RESIDENTIAL: SERIES[1], HIGHWAY: GRID}
    width = {CITY: 0.7, RESIDENTIAL: 0.35, HIGHWAY: 0.6}
    for label in (RESIDENTIAL, HIGHWAY, CITY):
        for lab, pts in shapes:
            if lab == label and len(pts) > 1:
                p = np.array(pts)
                ax.plot(p[:, 0], p[:, 1], color=colour[label], lw=width[label], solid_capstyle="round", zorder=1)
    r = np.array(list(rsus.values()))
    ax.scatter(r[:, 0], r[:, 1], s=4, marker="s", color=INK2, linewidth=0, zorder=2)
    ax.plot(xs, ys, color=INK, lw=1.1, zorder=3)
    for v in crossings[vehicle]:
        k = int(np.searchsorted(ts, v["entry_time_s"]))
        k = min(k, len(ts) - 1)
        ax.scatter(xs[k], ys[k], s=22, marker="o", color="white", edgecolor=INK, linewidth=1.0, zorder=4)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    span = 1000.0
    x0, y0 = np.nanmin(r[:, 0]), np.nanmin(r[:, 1]) - 150
    ax.plot([x0, x0 + span], [y0, y0], color=INK, lw=1.2)
    ax.text(x0 + span / 2, y0 - 60, "1 km", ha="center", va="top", fontsize=6.5, color=INK2)
    handles = [Line2D([], [], color=SERIES[0], lw=1.5, label="city-street region"),
               Line2D([], [], color=SERIES[1], lw=1.5, label="residential region"),
               Line2D([], [], color=GRID, lw=1.5, label="highway (no region)"),
               Line2D([], [], marker="s", ls="", color=INK2, markersize=2.5, label=f"RSU, 300 m ({len(r)})"),
               Line2D([], [], color=INK, lw=1.1, label="one vehicle, 07:00-09:00"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=INK, label="region crossing")]
    ax.legend(handles=handles, fontsize=6, loc="lower right", handlelength=1.4, borderaxespad=0.1)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0); fig.savefig(out / "fig_scenario.pdf", bbox_inches="tight", pad_inches=0.02); fig.savefig(out / "fig_scenario.png", dpi=300, bbox_inches="tight", pad_inches=0.02); plt.close(fig); print("saved fig_scenario")


def over_time(root: Path, out: Path) -> None:
    d = json.loads((root / "artifacts/vehicular/main_analysis.json").read_text())["descriptive"]
    configs = [("local", "Local"), ("full_ideal", "Full, ideal links"), ("full_nominal", "Full, nominal (300 m)"),
               ("full_sparse", "Full, sparse (600 m)"), ("partial_nominal", "Partial, nominal")]
    horizons = [0, 30, 60, 120]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.2), sharex=True)
    for ax, outcome, title in ((axes[0], "adaptation", "Destination adaptation (pp)"),
                               (axes[1], "retention_loss", "Source retention loss (pp)")):
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        for k, (cfg, label) in enumerate(configs):
            y = [0.0] + [float(np.mean(list(d[cfg][f"{outcome}@{h}"].values()))) for h in horizons[1:]]
            ax.plot(horizons, y, color=SERIES[k], lw=2, marker="o", markersize=4, label=label,
                    markeredgecolor="white", markeredgewidth=0.6)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("Time after crossing (s)")
        ax.set_xticks(horizons)
    axes[1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "fig_time")


def direction(root: Path, out: Path) -> None:
    from .direction_probe import direction_type
    m = json.loads((root / "artifacts/vehicular/direction_probe/models.json").read_text())
    runs, classes = m["runs"], m["classes"]
    main = ["city_day", "city_dusk", "city_night", "res_day", "res_dusk", "res_night"]
    names = {"city_day": "city day", "city_dusk": "city dusk", "city_night": "city night",
             "res_day": "res. day", "res_dusk": "res. dusk", "res_night": "res. night"}
    gap = np.array([[np.mean([100 * (runs[k][f"{s}|{s}"]["S"] - runs[k][f"{s}|{d}"]["S"]) for k in runs])
                     for d in main] for s in main])
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.55), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    im = ax.imshow(np.clip(gap, 0, None), cmap=cmap, vmin=0, vmax=25)
    for i in range(6):
        for j in range(6):
            v = gap[i, j]
            ax.text(j, i, "" if i == j else f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 13 else INK)
    ax.set_xticks(range(6), [names[x] for x in main], rotation=40, ha="right")
    ax.set_yticks(range(6), [names[x] for x in main])
    ax.set_xlabel("Evaluated on")
    ax.set_ylabel("Warm model trained on")
    ax.set_title("(a) Off-domain accuracy loss (pp)", fontsize=8, loc="left", color=INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6, length=0)
    ax = axes[1]
    labels = ["pedestrian", "car", "truck", "traffic light", "traffic sign"]
    domains = m["domains"]
    cross = [(s, d) for s in domains for d in domains if s != d and s.startswith("res") != d.startswith("res")]
    width = 0.38
    for k, (kind, label) in enumerate((("leaving_night", "leaving night"), ("entering_night", "entering night"))):
        pairs = [p for p in cross if direction_type(*p) == kind]
        vals = [np.mean([100 * (runs[r][f"{s}|{s}"]["per_class"][c] - runs[r][f"{s}|{d}"]["per_class"][c])
                         for (s, d) in pairs for r in runs]) for c in classes]
        x = np.arange(len(classes)) + (k - 0.5) * width
        ax.bar(x, vals, width=width - 0.04, color=SERIES[k], label=f"{label} ({len(pairs)} pairs)", zorder=2)
    ax.set_xticks(range(len(classes)), labels, rotation=25, ha="right")
    ax.set_ylabel("Accuracy lost (pp)")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_title("(b) Per-class loss of warm models", fontsize=8, loc="left", color=INK)
    ax.legend(fontsize=6.5, loc="upper left")
    save(fig, out, "fig_direction")


def direction_campaign(root: Path, out: Path) -> None:
    c = json.loads((root / "artifacts/vehicular/direction_probe/campaign.json").read_text())
    kinds = [("leaving_night", "leaving\nnight"), ("entering_night", "entering\nnight"), ("no_night", "no\nnight")]
    configs = [("local", "Local"), ("full_nominal", "Full, nominal"), ("full_sparse", "Full, sparse")]
    colours = [SERIES[0], SERIES[2], SERIES[3]]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.1), sharey=True)
    for ax, outcome, title in ((axes[0], "arrival_gap", "(a) Arrival gap (pp)"),
                               (axes[1], "retention_loss", "(b) Source retention loss at 60 s (pp)")):
        width = 0.26
        for k, (cfg, label) in enumerate(configs):
            vals = [c[cfg][kind][outcome]["mean"] for kind, _ in kinds]
            err = [c[cfg][kind][outcome]["sd_blocks"] / np.sqrt(c[cfg][kind][outcome]["n_blocks"]) for kind, _ in kinds]
            x = np.arange(len(kinds)) + (k - 1) * width
            ax.bar(x, vals, width=width - 0.03, color=colours[k], label=label, zorder=2)
            ax.errorbar(x, vals, yerr=err, fmt="none", ecolor=INK2, elinewidth=0.7, capsize=0, zorder=3)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xticks(range(len(kinds)), [k for _, k in kinds])
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
    axes[0].legend(fontsize=6.5, loc="upper right")
    save(fig, out, "fig_direction_campaign")


def local_lr(root: Path, out: Path) -> None:
    a = json.loads((root / "artifacts/vehicular/readiness/adapt_grid.json").read_text())["by_setting"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.axhline(0, color=MUTED, lw=0.6)
    for k, (loss, label) in enumerate((("ce", "cross entropy"), ("logit_adjusted", "logit-adjusted"))):
        rows = sorted((v for v in a.values() if v["loss"] == loss), key=lambda v: v["lr"])
        lr = [v["lr"] for v in rows]
        g = np.array([v["mean_gain_pp"]["6"] for v in rows])
        sd = np.array([v["within_pair_stream_sd_pp"]["6"] for v in rows])
        ax.fill_between(lr, g - sd, g + sd, color=SERIES[k], alpha=0.15, lw=0)
        ax.plot(lr, g, color=SERIES[k], lw=2, marker="o", markersize=4, markeredgecolor="white",
                markeredgewidth=0.6, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Local learning rate")
    ax.set_ylabel("Destination gain at 60 s (pp)")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.legend(fontsize=6.5, loc="lower left")
    save(fig, out, "fig_local_lr")


def severity(root: Path, out: Path) -> None:
    """Primary outcome: corrected replication (black), original campaign and extension (grey)."""
    rep = json.loads((root / "artifacts/vehicular/replication_analysis.json").read_text())
    orig = json.loads((root / "artifacts/vehicular/main_analysis.json").read_text())
    ext = json.loads((root / "artifacts/vehicular/ext_analysis.json").read_text())
    md, p, s = rep["metadata"], rep["primary"], rep["secondary"]
    names = sorted(md, key=lambda a: md[a]["mmd"])
    x = np.array([md[a]["mmd"] for a in names])
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.scatter(x, [orig["primary"]["assignment_values_pp"][a] for a in names], marker="x", s=16, color=MUTED,
               linewidth=0.9, zorder=2, label="original campaign")
    em = {a: m for a, m in ext["metadata"].items() if a.startswith("x_")}
    ax.scatter([em[a]["mmd"] for a in em], [ext["prediction"]["assignments"][a]["observed"] for a in em], marker="o",
               s=16, facecolor="white", edgecolor=MUTED, linewidth=0.8, zorder=2, label="extension (original setup)")
    yc = [s["primary_from_city_street"]["values"][a] for a in names]
    yr = [s["primary_from_residential"]["values"][a] for a in names]
    y = [p["assignment_values_pp"][a] for a in names]
    for xi, a, b in zip(x, yc, yr):
        ax.plot([xi, xi], [a, b], color=GRID, lw=0.8, zorder=1)
    ax.scatter(x, yc, marker="^", s=20, color=SERIES[0], edgecolor="white", linewidth=0.6, zorder=3, label="from city street")
    ax.scatter(x, yr, marker="s", s=16, color=SERIES[1], edgecolor="white", linewidth=0.6, zorder=3, label="from residential")
    ax.scatter(x, y, marker="o", s=30, color=INK, edgecolor="white", linewidth=0.8, zorder=4, label="replication, both directions")
    f = p["fit"]
    dbar = np.mean([md[a]["difficulty"] for a in names])
    xs = np.linspace(0.045, 0.27, 50)
    ax.plot(xs, f["intercept"]["beta"] + f["mmd"]["beta"] * xs + f["difficulty"]["beta"] * dbar, color=INK, lw=1.2, zorder=2)
    ax.set_xlabel("Region difference (ResNet-18 MMD)")
    ax.set_ylabel("Arrival gap vs. control (pp)")
    ax.legend(fontsize=5.8, loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    save(fig, out, "fig_severity")


def absolute_time_corrected(root: Path, out: Path) -> None:
    """As absolute_time, for the corrected mitigation study (parked cars switched off)."""
    absolute_time(root, out, "artifacts/vehicular/mitigation_corrected_analysis.json", "Full")


def absolute_time(root: Path, out: Path, source: str = "artifacts/vehicular/mitigation_analysis.json",
                  full_label: str = "Full (shared init.)") -> None:
    """Absolute destination accuracy after a crossing: local, corrected collaboration and mitigations (traffic 42)."""
    m = json.loads((root / source).read_text())["levels_pct"]
    series = [("local", "Local"), ("full_nominal", full_label), ("partial_nominal", "Partial"),
              ("severity_nominal", "B: severity-aware"), ("provenance_nominal", "A: provenance aggr."),
              ("cache_nominal", "C: per-region cache")]
    colours = SERIES + ["#008300"]
    t = [0, 30, 60, 120]
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    for k, (c, label) in enumerate(series):
        y = [m[c]["dest_arrival"], m[c]["dest_30"], m[c]["dest_60"], m[c]["dest_120"]]
        ax.plot(t, y, color=colours[k], lw=1.8, marker="o", markersize=3.5, markeredgecolor="white",
                markeredgewidth=0.5, label=label)
    ax.set_xticks(t)
    ax.set_xlabel("Time after crossing (s)")
    ax.set_ylabel("Destination accuracy (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.legend(fontsize=5.8, loc="lower right", ncol=2, handlelength=1.4)
    save(fig, out, "fig_time")


def direction_replication(root: Path, out: Path) -> None:
    c = json.loads((root / "artifacts/vehicular/direction_probe/campaign_replication.json").read_text())
    kinds = [("leaving_night", "leaving\nnight"), ("entering_night", "entering\nnight"), ("no_night", "no\nnight")]
    configs = [("local", "Local"), ("full_nominal", "Full (shared init.)")]
    colours = [SERIES[0], SERIES[2]]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.1), sharey=True)
    for ax, outcome, title in ((axes[0], "arrival_gap", "(a) Arrival gap (pp)"),
                               (axes[1], "retention_loss", "(b) Source retention loss at 60 s (pp)")):
        width = 0.36
        for k, (cfg, label) in enumerate(configs):
            vals = [c[cfg][kind][outcome]["mean"] for kind, _ in kinds]
            err = [c[cfg][kind][outcome]["sd_blocks"] / np.sqrt(c[cfg][kind][outcome]["n_blocks"]) for kind, _ in kinds]
            x = np.arange(len(kinds)) + (k - 0.5) * width
            ax.bar(x, vals, width=width - 0.04, color=colours[k], label=label, zorder=2)
            ax.errorbar(x, vals, yerr=err, fmt="none", ecolor=INK2, elinewidth=0.7, capsize=0, zorder=3)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xticks(range(len(kinds)), [k for _, k in kinds])
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.set_title(title, fontsize=8, loc="left", color=INK)
    axes[0].legend(fontsize=6.5, loc="upper right")
    save(fig, out, "fig_direction_campaign")


def pipeline(root: Path, out: Path) -> None:
    """Framework overview: three input lanes feed the federated replay, then evaluation."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(COL_W * 2, 2.35))
    ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")

    def box(x, y, w, h, title, body, accent):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    facecolor="white", edgecolor=GRID, linewidth=0.8, zorder=2))
        ax.add_patch(FancyBboxPatch((x, y), 0.9, h, boxstyle="square,pad=0", facecolor=accent,
                                    edgecolor="none", zorder=3))
        ax.text(x + 2.0, y + h - 1.4, title, fontsize=6.8, fontweight="bold", color=INK, va="top", zorder=4)
        ax.text(x + 2.0, y + h - 4.6, body, fontsize=5.9, color=INK2, va="top", linespacing=1.25, zorder=4)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                     color=MUTED, linewidth=0.9, shrinkA=1, shrinkB=1, zorder=1,
                                     connectionstyle="arc3,rad=0"))

    lanes = [  # (y, accent, label, box1, box2)
        (23.5, SERIES[0], "Mobility",
         ("Traffic (SUMO, MoST)", "Monaco, 07:00-09:00\n3 traffic seeds, 1,000 cars"),
         ("Regions by road class", "city street / residential\n~2,100 crossings per seed")),
        (12.5, SERIES[1], "Data",
         ("Driving data (BDD100K)", "32 px object crops, 10 classes\nscene x time-of-day pools"),
         ("Domain assignment", "one domain per region\nMMD on frozen ResNet-18")),
        (1.5, SERIES[2], "Connectivity",
         ("RSUs + 802.11p links", "300 m / 600 m spacing\nTR 38.901 UMi, MCS rates"),
         ("Calibrated vs. Veins", "MAC overhead 0.30 ms\nRSU capacity 11 Mb/s")),
    ]
    w, h = 20.5, 9.0
    for y, accent, label, b1, b2 in lanes:
        ax.text(0.2, y + h / 2, label, fontsize=6.8, color=accent, rotation=90, va="center", ha="left",
                fontweight="bold")
        box(3.0, y, w, h, *b1, accent)
        box(26.0, y, w, h, *b2, accent)
        arrow(3.0 + w + 0.4, y + h / 2, 26.0 - 0.4, y + h / 2)
    cx, cy, cw, ch = 50.0, 4.0, 24.5, 26.0
    box(cx, cy, cw, ch, "Federated replay",
        "every 10 s round:\n1. local SGD on observed crops\n   (logit-adjusted, 8 per round)\n"
        "2. upload to the regional server\n   if a contact allows\n"
        "3. regional aggregation\n4. download + mix with $\\alpha$\n\n"
        "8 configurations: local, full,\npartial, replay; ideal / 300 m /\n600 m links; unchanged-data\ncontrols",
        INK)
    for y, *_ in lanes:
        arrow(26.0 + w + 0.4, y + h / 2, cx - 0.4, min(max(y + h / 2, cy + 2), cy + ch - 2))
    ex = 77.5
    box(ex, 18.5, 22.0, 12.0, "Crossing outcomes",
        "arrival gap, retention loss,\nadaptation at 30/60/120 s\n(supported-class macro);\nminus the paired control", MUTED)
    box(ex, 3.0, 22.0, 12.0, "Frozen analyses",
        "main: gap ~ MMD + difficulty\n(9 assignments, 648 runs)\nextension: 6 intermediate\npairs (108 runs)", MUTED)
    arrow(cx + cw + 0.4, cy + ch * 0.75, ex - 0.4, 24.5)
    arrow(ex + 11.0, 18.5 - 0.4, ex + 11.0, 15.0 + 0.4)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_pipeline.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved fig_pipeline")


def severity_corrected(root: Path, out: Path) -> None:
    """Primary outcome: corrected campaign, parked cars off (black); replication and extension,
    both run with parked cars learning (grey)."""
    cor = json.loads((root / "artifacts/vehicular/corrected_analysis.json").read_text())
    rep = json.loads((root / "artifacts/vehicular/replication_analysis.json").read_text())
    ext = json.loads((root / "artifacts/vehicular/ext_analysis.json").read_text())
    md, p, s = cor["metadata"], cor["primary"], cor["secondary"]
    names = sorted(md, key=lambda a: md[a]["mmd"])
    x = np.array([md[a]["mmd"] for a in names])
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.scatter(x, [rep["primary"]["assignment_values_pp"][a] for a in names], marker="x", s=16, color=MUTED,
               linewidth=0.9, zorder=2, label="before correction (replication)")
    em = {a: m for a, m in ext["metadata"].items() if a.startswith("x_")}
    ax.scatter([em[a]["mmd"] for a in em], [ext["prediction"]["assignments"][a]["observed"] for a in em], marker="o",
               s=16, facecolor="white", edgecolor=MUTED, linewidth=0.8, zorder=2, label="extension (before correction)")
    yc = [s["primary_from_city_street"]["values"][a] for a in names]
    yr = [s["primary_from_residential"]["values"][a] for a in names]
    y = [p["assignment_values_pp"][a] for a in names]
    for xi, a, b in zip(x, yc, yr):
        ax.plot([xi, xi], [a, b], color=GRID, lw=0.8, zorder=1)
    ax.scatter(x, yc, marker="^", s=20, color=SERIES[0], edgecolor="white", linewidth=0.6, zorder=3, label="from city street")
    ax.scatter(x, yr, marker="s", s=16, color=SERIES[1], edgecolor="white", linewidth=0.6, zorder=3, label="from residential")
    ax.scatter(x, y, marker="o", s=30, color=INK, edgecolor="white", linewidth=0.8, zorder=4, label="corrected, both directions")
    f = p["fit"]
    dbar = np.mean([md[a]["difficulty"] for a in names])
    xs = np.linspace(0.045, 0.27, 50)
    ax.plot(xs, f["intercept"]["beta"] + f["mmd"]["beta"] * xs + f["difficulty"]["beta"] * dbar, color=INK, lw=1.2, zorder=2)
    ax.set_xlabel("Region difference (ResNet-18 MMD)")
    ax.set_ylabel("Arrival gap vs. control (pp)")
    ax.legend(fontsize=5.6, loc="upper left", handletextpad=0.3, borderaxespad=0.2)
    save(fig, out, "fig_severity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", help="figure functions to run (default: all)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    corrected = (severity_corrected, absolute_time_corrected)
    for f in (direction, local_lr, scenario, pipeline, severity, absolute_time, direction_replication) + corrected:
        if (not args.only and f not in corrected) or (args.only and f.__name__ in args.only):
            f(args.root, args.out)


if __name__ == "__main__":
    main()
