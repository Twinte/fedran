"""P1 main figure, v3 (reviewer L.P.): three separate plots for subfigures, no embedded titles, grids,
y-axis label on every plot. Reads only frozen analysis outputs in data_lust/ (same data as v2):
    python fig_p1_v3.py <out_dir> [json_dir]
Writes fig_p1_a.pdf (BDD100K net loss vs MMD), fig_p1_b.pdf (SHIFT Monaco, direction costs and net),
fig_p1_c.pdf (fog contrast under each traffic mix; exploratory)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

OUT = Path(sys.argv[1])
J = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "data_lust"
load = lambda name: json.loads((J / name).read_text())

C_MO, C_LU = "#1f5fa8", "#d9822b"          # Monaco, Luxembourg
C_CITY, C_RES, C_NET = "#c2491d", "#2a7f62", "0.15"
SIZE = (2.35, 1.95)                         # one third of a two-column figure

plt.rcParams.update({"font.size": 8, "legend.fontsize": 7, "axes.labelsize": 8,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.6, "axes.axisbelow": True})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# (a) BDD100K net loss, both cities
fig, a = plt.subplots(figsize=SIZE)
meta = load("corrected_analysis.json")["metadata"]
names = sorted(meta)
x = np.array([meta[n]["mmd"] for n in names])
for f, c, lab, m in (("corrected_analysis.json", C_MO, "Monaco", "o"),
                     ("lust_corrected_analysis.json", C_LU, "Luxembourg", "s")):
    v = load(f)["primary"]["assignment_values_pp"]
    y = np.array([v[n] for n in names])
    a.scatter(x, y, s=24, c=c, marker=m, label=lab, zorder=3, edgecolors="white", linewidths=0.5)
    b1, b0 = np.polyfit(x, y, 1)
    xx = np.array([x.min(), x.max()])
    a.plot(xx, b0 + b1 * xx, c=c, lw=1.2, zorder=2)
a.axhline(0, c="0.6", lw=0.7, zorder=1)
a.set_xlabel("Region difference (MMD)")
a.set_ylabel("Net accuracy loss (pp)")
a.legend(frameon=False, loc="upper left", handletextpad=0.2)
save(fig, "fig_p1_a")

# (b) SHIFT Monaco: direction costs and net loss
fig, a = plt.subplots(figsize=SIZE)
d = load("shift_analysis.json")
smeta = load("metadata.json")["assignments"]
sn = sorted(smeta)
sx = np.array([smeta[n]["mmd"] for n in sn])
series = ((d["secondary"]["from_city_street"]["values"], C_CITY, "^", "leaving city streets"),
          (d["secondary"]["from_residential"]["values"], C_RES, "v", "leaving residential"),
          (d["primary"]["assignment_values_pp"], C_NET, "o", "net (all crossings)"))
for vals, c, m, lab in series:
    a.scatter(sx, [vals[n] for n in sn], s=14 if c != C_NET else 16, c=c, marker=m, label=lab,
              zorder=3 if c == C_NET else 2, edgecolors="white", linewidths=0.3)
a.axhline(0, c="0.4", lw=0.8, zorder=1)
a.set_ylim(-44, 62)
a.set_xlabel("Region difference (MMD)")
a.set_ylabel("Accuracy lost on arrival (pp)")
a.legend(frameon=False, loc="upper left", handletextpad=0.1, labelspacing=0.2, borderaxespad=0.1)
a.text(0.99, 0.03, "below 0: gain", transform=a.transAxes, ha="right", va="bottom", fontsize=7, color="0.35")
save(fig, "fig_p1_b")

# (c) traffic mix sets the net contrast (exploratory)
fig, a = plt.subplots(figsize=SIZE)
dd = load("lust_direction_age.json")
obs = {"most": dd["most"]["contrast_pp"], "lust": dd["lust"]["contrast_pp"]}
swap = dd["direction_standardized_contrast_pp"]
share = dd["share_from_residential"]
vals = {("most", "most"): obs["most"], ("most", "lust"): swap["lust_gaps_with_most_direction_mix"],
        ("lust", "most"): swap["most_gaps_with_lust_direction_mix"], ("lust", "lust"): obs["lust"]}
w = 0.36
for i, mix in enumerate(("most", "lust")):
    for j, (costs, c) in enumerate((("most", C_MO), ("lust", C_LU))):
        observed = mix == costs
        xb = i + (j - 0.5) * w
        a.bar(xb, vals[(mix, costs)], w, color=c if observed else "white", edgecolor=c,
              hatch=None if observed else "////", lw=1.0, zorder=2)
        a.text(xb, vals[(mix, costs)] + 0.12, f"{vals[(mix, costs)]:.1f}", ha="center", fontsize=7)
a.set_xticks([0, 1])
a.set_xticklabels([f"Monaco traffic\n({100 * share['most']:.0f}% leave resid.)",
                   f"Luxembourg traffic\n({100 * share['lust']:.0f}% leave resid.)"], fontsize=7)
a.grid(axis="x", visible=False)
a.set_ylabel("Fog contrast (pp)")
a.set_ylim(0, 7.8)
a.legend(handles=[Patch(color=C_MO, label="Monaco's costs"), Patch(color=C_LU, label="Luxembourg's costs"),
                  Patch(facecolor="white", edgecolor="0.3", hatch="////", label="traffic swapped")],
         frameon=False, loc="upper right", handlelength=1.2, handletextpad=0.3, labelspacing=0.2, fontsize=6.5)
save(fig, "fig_p1_c")
print("ok", obs, swap)
