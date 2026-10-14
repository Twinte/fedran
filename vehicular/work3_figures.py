"""Work 3 paper figures and tables from the frozen outputs (no new runs, no new analysis decisions).

    python -m vehicular.work3_figures --out artifacts/work3/figures

Sources: artifacts/work3/p12bis/p12bis_analysis.json and p12bis_detail.txt (Study 1),
artifacts/work3/p3/p3_analysis.json and the P3 run directories (Study 2),
artifacts/work3/strength/strength_candidates.json (Table 2).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .paper_figures import COL_W, GRID, INK, INK2, MUTED, SERIES, save


def save_with_legend(fig, out: Path, name: str, handles, labels, ncol: int, bottom: float = 0.16) -> None:
    """Legend below the panels, outside the plotting area."""
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=6.3, handletextpad=0.3, columnspacing=1.0,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.4, rect=(0, bottom, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    plt.close(fig)
    print("saved", name)

W3 = Path("artifacts/work3")
BACKGROUNDS = ("B0", "B1", "B2a", "B2b")
BG_LABEL = {"B0": "control", "B1": "day-day", "B2a": "day-night", "B2b": "night-day"}
DET_LABEL = {"D1_fedalert": "FedAlert (D1)", "D3_magnitude": "Update norm (D3)", "D4_v2v": "V2V fleet (D4)",
             "D5_v2v_located": "V2V located (D5)", "D1c_fedalert": "CARAVAN (D1c)",
             "D3c_magnitude": "Update norm ctx (D3c)", "D5c_v2v_located": "V2V ctx (D5c)", "D2_rsu_ph": "RSU (D2)"}
POLICY_LABEL = {"p3_frozen": "never adapt", "p3_continuous": "standard FL", "p3_always": "always retrain",
                "p3_flash": "Flash", "p3_trig_D1": "on FedAlert alarms", "p3_trig_D1c": "CARAVAN w/o validation",
                "p3_trig_D2": "on RSU alarms", "p3_oracle": "oracle"}
POLICY_STYLE = {"p3_frozen": (MUTED, "o"), "p3_continuous": (INK2, "v"), "p3_always": (SERIES[3], "s"),
                "p3_flash": (SERIES[4], "D"), "p3_trig_D1": (SERIES[1], "^"), "p3_trig_D1c": (SERIES[0], "*"),
                "p3_trig_D2": (SERIES[2], "P"), "p3_oracle": (INK, "X")}
LEVELS = ("nochange", "S1", "S2")
LEVEL_LABEL = {"nochange": "no change", "S1": "S1 (pedestrian-truck)", "S2": "S2 (light-sign)"}


def fig_inflation(out: Path) -> None:
    """Study 1: false alarms per region-hour, original vs context-aware detectors (P1/P2-bis, calibrated)."""
    r = json.loads((W3 / "p12bis/p12bis_analysis.json").read_text())["detectors"]
    pairs = [("D1_fedalert", "D1c_fedalert"), ("D3_magnitude", "D3c_magnitude"), ("D5_v2v_located", "D5c_v2v_located"),
             ("D4_v2v", None)]
    fig, ax = plt.subplots(figsize=(COL_W * 2, 2.3))
    width, x0 = 0.19, 0
    ticks, labels = [], []
    for orig, ctx in pairs:
        for k, det in enumerate([d for d in (orig, ctx) if d]):
            fa = r[det]["fa_per_region_hour"]["calibrated"]
            for j, b in enumerate(BACKGROUNDS):
                ax.bar(x0 + j * width, fa[b], width * 0.92, color=[MUTED, SERIES[3], SERIES[1], SERIES[0]][j],
                       label=BG_LABEL[b] if x0 == 0 else None, zorder=2)
            ticks.append(x0 + 1.5 * width)
            labels.append(DET_LABEL[det].replace(" (", "\n("))
            x0 += 4 * width + 0.25
        x0 += 0.25
    ax.axhline(0.5, color=INK2, lw=0.8, ls="--", zorder=1)
    ax.text(ticks[2] - 0.5, 0.58, "calibration budget (control)", fontsize=6.5, color=INK2, ha="left", va="bottom")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("False alarms per region-hour")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.legend(fontsize=6.5, ncol=4, loc="upper right", title="background (no change)", title_fontsize=6.5)
    save(fig, out, "fig_w3_inflation")


def _detail() -> tuple[dict, dict]:
    hits, chance = {}, {}
    for line in (W3 / "p12bis/p12bis_detail.txt").read_text().splitlines():
        m = re.match(r"== (\S+) tau \S+\s+chance .*?: (.*)$", line)
        if m:
            vals = dict(re.findall(r"(B\w+) ([\d.]+)", m.group(2)))
            chance[m.group(1)] = float(np.mean([float(vals[b]) for b in ("B1", "B2a", "B2b")]))
            continue
        m = re.match(r"(\S+)\s+(S\d) (B\w+)\s+city (\d)/6 resi (\d)/6", line)
        if m:
            det, s, b, c, res = m.groups()
            h = hits.setdefault((det, s), {"city": 0, "residential": 0})
            h["city"] += int(c)
            h["residential"] += int(res)
    return hits, chance


def fig_detection(out: Path) -> None:
    """Study 1: detection rate by change strength and region (B1 + B2a + B2b, 18 region-runs each)."""
    hits, chance = _detail()
    dets = ["D1_fedalert", "D1c_fedalert", "D2_rsu_ph", "D5c_v2v_located"]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.5), sharey=True)
    for ax, region, title in ((axes[0], "city", "(a) Region where the change starts (city)"),
                              (axes[1], "residential", "(b) Region it spreads to (residential)")):
        for k, det in enumerate(dets):
            y = [100 * hits[(det, s)][region] / 18 for s in ("S1", "S2", "S3")]
            x = np.arange(3) + (k - 1.5) * 0.19
            col = [SERIES[1], SERIES[0], SERIES[2], SERIES[4]][k]
            ax.bar(x, y, 0.17, color=col, label=DET_LABEL[det] if region == "city" else None, zorder=2)
            ax.plot(x, [100 * chance[det]] * 3, ls="none", marker="_", markersize=7, color=INK, zorder=3)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["S1\n1-11 pp", "S2\n15-32 pp", "S3\n39-74 pp"], fontsize=6.8)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("Changes detected within 20 min (%)")
    axes[0].plot([], [], ls="none", marker="_", markersize=7, color=INK, label="hit by chance (false-alarm rate)")
    h, l = axes[0].get_legend_handles_labels()
    save_with_legend(fig, out, "fig_w3_detection", h, l, ncol=5, bottom=0.12)


def fig_frontier(out: Path) -> None:
    """Study 2: whole-run accuracy vs uploads per policy (P3 levels, 12 blocks each)."""
    lv = json.loads((W3 / "p3/p3_analysis.json").read_text())["levels"]
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 2, 2.7), sharex=True)
    for ax, ch in zip(axes, LEVELS):
        for p, (col, mk) in POLICY_STYLE.items():
            key = f"{ch}|{p}"
            if key not in lv:
                continue
            ax.scatter(max(lv[key]["uploads"], 30), lv[key]["acc_whole_pp"], color=col, marker=mk, s=34 if mk != "*" else 70,
                       edgecolor="white", linewidth=0.5, zorder=3, label=POLICY_LABEL[p] if ch == "S2" else None)
        ax.set_xscale("log")
        ax.margins(x=0.08, y=0.14)
        ax.set_title(LEVEL_LABEL[ch], fontsize=8, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.set_xlabel("Uploads per run (log scale)")
    axes[0].set_ylabel("Whole-run accuracy (%)")
    h, l = axes[2].get_legend_handles_labels()
    save_with_legend(fig, out, "fig_w3_frontier", h, l, ncol=4, bottom=0.2)


def _p3_runs() -> dict:
    from .p3_analysis import BACKGROUNDS as BG, BURN_IN, POLICIES, REPLICATES, run_dir
    rows = {}
    for ch in LEVELS:
        for p in POLICIES:
            if ch == "nochange" and p == "p3_oracle":
                continue
            for b in BG:
                for t, s in REPLICATES:
                    e = dict(np.load(run_dir(t, ch, b, s, p) / "p3" / "vehicle_eval.npz"))
                    rows[(ch, p, b, t, s)] = e
    return rows, BURN_IN


def fig_region(out: Path, rows: dict, burn_in: int) -> None:
    """Study 2 (descriptive): accuracy change against never adapting, by region."""
    pols = ["p3_trig_D1c", "p3_trig_D1", "p3_trig_D2", "p3_oracle", "p3_flash", "p3_always"]
    blocks = sorted({(b, t, s) for (_, _, b, t, s) in rows})
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 2, 2.6), sharey=True)
    for ax, ch in zip(axes, LEVELS):
        for k, p in enumerate(pols):
            if (ch, p, *blocks[0]) not in rows:
                continue
            for j, (res, hatch) in enumerate(((False, None), (True, "///"))):
                d = []
                for b, t, s in blocks:
                    e, f = rows[(ch, p, b, t, s)], rows[(ch, "p3_frozen", b, t, s)]
                    me = (e["round"] >= burn_in) & (e["region"] == res)
                    mf = (f["round"] >= burn_in) & (f["region"] == res)
                    d.append(100 * (e["macro"][me].mean() - f["macro"][mf].mean()))
                d = np.array(d)
                half = 2.200985 * d.std(ddof=1) / np.sqrt(len(d))
                x = k + (j - 0.5) * 0.38
                ax.bar(x, d.mean(), 0.36, color=POLICY_STYLE[p][0], hatch=hatch, edgecolor="white", linewidth=0.3, zorder=2)
                ax.plot([x, x], [d.mean() - half, d.mean() + half], color=INK2, lw=0.8, zorder=3)
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_xticks(range(len(pols)))
        ax.set_xticklabels([POLICY_LABEL[p].replace("on ", "").replace(" alarms", "") for p in pols], rotation=40,
                           ha="right", fontsize=6.3)
        ax.set_title(LEVEL_LABEL[ch], fontsize=8, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    axes[0].set_ylabel("Gain over never adapting (pp)", fontsize=7)
    from matplotlib.patches import Patch
    h = [Patch(facecolor=MUTED, label="city (where the change starts; 60 training vehicles per round)"),
         Patch(facecolor=MUTED, hatch="///", edgecolor="white", label="residential (18 per round)")]
    save_with_legend(fig, out, "fig_w3_region", h, [x.get_label() for x in h], ncol=2, bottom=0.08)


def fig_timecourse(out: Path, rows: dict) -> None:
    """Study 2: vehicle accuracy over time under S2, mean over the 12 blocks."""
    pols = ["p3_frozen", "p3_continuous", "p3_trig_D1", "p3_trig_D1c", "p3_trig_D2", "p3_oracle", "p3_flash", "p3_always"]
    fig, ax = plt.subplots(figsize=(COL_W * 2, 2.3))
    for p in pols:
        series = []
        for key, e in rows.items():
            if key[0] == "S2" and key[1] == p:
                r = np.unique(e["round"])
                series.append([100 * e["macro"][e["round"] == x].mean() for x in r])
        m = np.mean(np.array(series), axis=0)
        minutes = 7 * 60 + r * 10 / 60
        ax.plot(minutes, m, color=POLICY_STYLE[p][0], lw=1.6 if p == "p3_trig_D1c" else 1.0, label=POLICY_LABEL[p])
    for t, txt in ((8 * 60, "change starts in city"), (8 * 60 + 20, "residential rule")):
        ax.axvline(t, color=INK2, lw=0.7, ls=":")
        ax.text(t + 1, 0.98, txt, fontsize=6.3, color=INK2, va="top", transform=ax.get_xaxis_transform())
    ax.axvspan(7 * 60, 7 * 60 + 30, color=GRID, alpha=0.35, lw=0, zorder=0)
    ax.text(7 * 60 + 15, 0.02, "burn-in (excluded)", fontsize=6.3, color=INK2, ha="center", va="bottom",
            transform=ax.get_xaxis_transform())
    ax.set_xticks([7 * 60, 7 * 60 + 30, 8 * 60, 8 * 60 + 30, 9 * 60])
    ax.set_xticklabels(["07:00", "07:30", "08:00", "08:30", "09:00"])
    ax.set_ylabel("Vehicle accuracy (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.legend(fontsize=6.0, ncol=4, loc="lower left")
    save(fig, out, "fig_w3_timecourse")


def tables(out: Path) -> None:
    s = json.loads((W3 / "strength/strength_candidates.json").read_text())["summary"]
    keep = {"M1 truck->car": "truck to car (P1/P2)", "M4 swap ped<->truck": "S1 pedestrian-truck",
            "M5 swap light<->sign": "S2 light-sign", "M6 swap car<->truck": "S3 car-truck"}
    lines = ["| Change | Accuracy drop (pp), min-max over 6 domains | Labels changed (%) |", "|---|---|---|"]
    for k, name in keep.items():
        a = [v["acc_drop_pp"] for v in s[k].values()]
        l = [v["label_share_pct"] for v in s[k].values()]
        lines.append(f"| {name} | {min(a):.1f} to {max(a):.1f} | {min(l):.0f} to {max(l):.0f} |")
    r = json.loads((W3 / "p3/p3_analysis.json").read_text())
    lv = r["levels"]
    lines += ["", "| Policy | " + " | ".join(f"{LEVEL_LABEL[c]} acc." for c in LEVELS) + " | Uploads (S2) |",
              "|---|" + "---|" * (len(LEVELS) + 1)]
    for p in POLICY_LABEL:
        cells = [f"{lv[f'{c}|{p}']['acc_whole_pp']:.1f}" if f"{c}|{p}" in lv else "-" for c in LEVELS]
        lines.append(f"| {POLICY_LABEL[p]} | " + " | ".join(cells) + f" | {lv[f'S2|{p}']['uploads']:.0f} |")
    lines += ["", f"P3 frozen verdict: {r['verdict']['verdict']}"]
    (out / "tables_w3.md").write_text("\n".join(lines) + "\n")
    print("saved tables_w3.md")


# ---- Study 3 (P4) ---------------------------------------------------------------------------
P4_LABEL = {"p4_frozen": "never adapt", "p4_flash": "Flash", "p4_trig_D1": "FedAlert", "p4_trig_D1_val": "FedAlert + validation",
            "p4_trig_D2": "server validation", "p4_trig_D8": "DDM", "p4_oracle": "oracle",
            "p4_trig_D1c": "CARAVAN w/o validation", "p4_trig_D1c_val": "CARAVAN"}
P4_STYLE = {"p4_frozen": (MUTED, "o", True), "p4_flash": (SERIES[4], "D", True), "p4_trig_D1": (SERIES[1], "^", False),
            "p4_trig_D1_val": (SERIES[1], "^", True), "p4_trig_D2": (SERIES[2], "P", True), "p4_trig_D8": (SERIES[3], "s", True),
            "p4_oracle": (INK, "X", True), "p4_trig_D1c": (SERIES[0], "*", False), "p4_trig_D1c_val": (SERIES[0], "*", True)}


def fig_p4_frontier(out: Path) -> None:
    """Study 3: accuracy vs uploads per policy (P4 levels, 18 pooled blocks). Hollow = without validation."""
    lv = json.loads((W3 / "p4/p4_analysis.json").read_text())["levels"]["all"]
    fig, axes = plt.subplots(1, 3, figsize=(COL_W * 2, 2.7), sharex=True)
    for ax, ch in zip(axes, LEVELS):
        for p, (col, mk, filled) in P4_STYLE.items():
            key = f"{ch}|{p}"
            if key not in lv:
                continue
            ax.scatter(max(lv[key]["uploads"], 30), lv[key]["acc_whole_pp"], marker=mk, s=34 if mk != "*" else 70,
                       facecolor=col if filled else "white", edgecolor=col if not filled else "white",
                       linewidth=0.5 if filled else 1.0, zorder=3, label=P4_LABEL[p] if ch == "S2" else None)
        ax.set_xscale("log")
        ax.margins(x=0.08, y=0.14)
        ax.set_title(LEVEL_LABEL[ch].replace("no change", "no real drift"), fontsize=8, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.set_xlabel("Uploads per run (log scale)")
    axes[0].set_ylabel("Vehicle accuracy (%)")
    h, l = axes[2].get_legend_handles_labels()
    save_with_legend(fig, out, "fig_w3_p4_frontier", h, l, ncol=3, bottom=0.27)


def fig_p4_regions(out: Path) -> None:
    """Study 3: accuracy change vs never adapting per region, ordered by training vehicles per round (descriptive)."""
    reg = json.loads((W3 / "p4/p4_analysis.json").read_text())["regions"]
    pols = [("trig_D1c_val", "CARAVAN", SERIES[0]), ("trig_D8", "DDM", SERIES[3]), ("flash", "Flash", SERIES[4])]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.6), sharey=False)
    for ax, ch, title in zip(axes, ("nochange", "S2"), ("(a) no real drift", "(b) S2 (light-sign)")):
        groups = {}
        for r in reg[ch]:
            lay = "road" if r["block"].startswith("road") else "districts"
            groups.setdefault((lay, r["region"]), []).append(r)
        keys = sorted(groups, key=lambda k: np.mean([r["trained_per_round"] for r in groups[k]]))
        x = np.arange(len(keys))
        for j, (p, lab, col) in enumerate(pols):
            vals = [np.mean([r[f"{p}_vs_frozen_pp"] for r in groups[k]]) for k in keys]
            ax.bar(x + (j - 1) * 0.26, vals, 0.26, color=col, label=lab if ch == "S2" else None, zorder=3)
        names = [("res." if g == "residential" else "city" if g == "city street" else g) for _, g in keys]
        ax.set_xticks(x, [f"{n}\n{np.mean([r['trained_per_round'] for r in groups[k]]):.0f}" for n, k in zip(names, keys)],
                      fontsize=6.5)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlabel("Region and training vehicles per round")
    axes[0].set_ylabel("Gain (pp)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.27, wspace=0.18)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_w3_p4_regions.{ext}", dpi=300)
    plt.close(fig)
    print("saved fig_w3_p4_regions")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--p4-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_p4_frontier(args.out)
    fig_p4_regions(args.out)
    if args.p4_only:
        return
    fig_inflation(args.out)
    fig_detection(args.out)
    fig_frontier(args.out)
    rows, burn_in = _p3_runs()
    fig_region(args.out, rows, burn_in)
    fig_timecourse(args.out, rows)
    tables(args.out)


if __name__ == "__main__":
    main()
