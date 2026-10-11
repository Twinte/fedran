"""Figures for the drift-impact characterization (artifacts/vehicular/impact/impact_analysis.json).

    python -m vehicular.impact_figures --out artifacts/vehicular/figures            # paper (English)
    python -m vehicular.impact_figures --out artifacts/vehicular/figures_pt --lang pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from .paper_figures import COL_W, GRID, INK, INK2, MUTED, SERIES, save

DRIFT = "full_nominal"
GROUP_COLOUR = {"0": MUTED, "1": SERIES[0], "2": SERIES[1]}

TEXT = {
    "en": {"before": "before", "time": "Time after crossing (s)", "acc": "Supported-class accuracy (%)",
           "collab": "(a) Collaborating vehicles", "local": "(b) Vehicles learning alone",
           "groups": {"0": "same lighting", "1": "adjacent lighting", "2": "day vs. night"},
           "dest": "in the destination", "origin": "back in the origin",
           "gap": "Arrival gap per crossing (pp)", "share": "Crossings (%)", "above": "{v:.0f}% above 10 pp",
           "still": "Still >10 pp below (%)", "stay": "Stay length (s)", "shorter": "Stays shorter than (%)",
           "dur_a": "(a) Day vs. night crossings", "dur_b": "(b) How long vehicles stay",
           "leaving": "leaving night", "entering": "entering night",
           "classes": ["pedestrian", "car", "truck", "traffic\nlight", "traffic\nsign", "macro"],
           "light": {"day": "day", "dusk": "dusk", "night": "night"}, "same": "same lighting",
           "cbar": "Arrival gap (pp); >0 = loss",
           "strategies": {"full_nominal": "full collaboration", "local": "local", "cache_nominal": "C: per-region cache",
                          "severity_nominal": "B: severity-aware", "partial_nominal": "partial",
                          "provenance_nominal": "A: provenance aggr."},
           "mit_a": "(a) Gain over full collaboration at 60 s", "mit_b": "(b) Day vs. night crossings",
           "gain": "Destination accuracy, difference (pp)", "dest_acc": "Destination accuracy (%)"},
    "pt": {"before": "antes", "time": "Tempo após cruzar (s)", "acc": "Acurácia (%)",
           "collab": "(a) Veículos que colaboram", "local": "(b) Veículos que aprendem sozinhos",
           "groups": {"0": "mesma iluminação", "1": "iluminação vizinha", "2": "dia vs. noite"},
           "dest": "no destino", "origin": "de volta à origem",
           "gap": "Perda na chegada, por cruzamento (pp)", "share": "Cruzamentos (%)", "above": "{v:.0f}% acima de 10 pp",
           "still": "Ainda >10 pp abaixo (%)", "stay": "Tempo de permanência (s)", "shorter": "Estadias mais curtas que (%)",
           "dur_a": "(a) Cruzamentos dia vs. noite", "dur_b": "(b) Quanto tempo os veículos ficam",
           "leaving": "saindo da noite", "entering": "entrando na noite",
           "classes": ["pedestre", "carro", "caminhão", "semáforo", "placa", "média"],
           "light": {"day": "dia", "dusk": "entardecer", "night": "noite"}, "same": "mesma iluminação",
           "cbar": "Perda na chegada (pp); >0 = perda",
           "strategies": {"full_nominal": "colaboração completa", "local": "sozinho", "cache_nominal": "C: cache por região",
                          "severity_nominal": "B: guiada pela severidade", "partial_nominal": "parcial",
                          "provenance_nominal": "A: excluir quem cruzou"},
           "mit_a": "(a) Ganho sobre a colaboração completa, 60 s", "mit_b": "(b) Cruzamentos dia vs. noite",
           "gain": "Acurácia no destino, diferença (pp)", "dest_acc": "Acurácia no destino (%)"},
}


def _fmt(lang: str, v: float, digits: int = 1) -> str:
    s = f"{v:.{digits}f}"
    return s.replace(".", ",") if lang == "pt" else s


def anatomy(r: dict, out: Path, lang: str) -> None:
    """Accuracy along a crossing: drop on arrival, recovery in the destination, loss in the origin."""
    T = TEXT[lang]
    x_before, times = -25, [0, 30, 60, 120]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.75), sharey=True)
    for ax, cfg, title in ((axes[0], DRIFT, T["collab"]), (axes[1], "local", T["local"])):
        for g in ("0", "1", "2"):
            d = r["trajectory"][f"{g}|all|{cfg}"]
            b = d["before"]["mean"]
            dest = [d[f"dest_{t}"]["mean"] for t in times]
            src = [d[f"src_{t}"]["mean"] for t in times[1:]]
            c = GROUP_COLOUR[g]
            lw = 2.0 if g == "2" else 1.3
            ax.plot([x_before] + times, [b] + dest, color=c, lw=lw, marker="o", markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.5, label=T["groups"][g], zorder=3)
            ax.plot([x_before] + times[1:], [b] + src, color=c, lw=0.9, ls="--", zorder=2)
        g2 = r["trajectory"][f"2|all|{cfg}"]
        drop = g2["before"]["mean"] - g2["dest_0"]["mean"]
        ax.annotate("", xy=(0, g2["dest_0"]["mean"]), xytext=(0, g2["before"]["mean"]),
                    arrowprops=dict(arrowstyle="->", color=SERIES[1], lw=0.9))
        ax.text(x_before, g2["dest_0"]["mean"], f"−{_fmt(lang, drop)} pp",
                color=SERIES[1], fontsize=7.5, va="bottom", ha="left", fontweight="bold")
        ax.axvline(0, color=GRID, lw=0.8, zorder=0)
        ax.set_xticks([x_before] + times)
        ax.set_xticklabels([T["before"]] + [str(t) for t in times])
        ax.set_xlabel(T["time"])
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    axes[0].set_ylabel(T["acc"])
    h = [plt.Line2D([], [], color=GROUP_COLOUR[g], lw=1.6, label=T["groups"][g]) for g in ("0", "1", "2")]
    h += [plt.Line2D([], [], color=INK2, lw=1.6, label=T["dest"]),
          plt.Line2D([], [], color=INK2, lw=0.9, ls="--", label=T["origin"])]
    fig.legend(handles=h, fontsize=6.5, loc="lower center", ncol=5, handlelength=1.8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.4, rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_anatomy.{ext}", dpi=300)
    plt.close(fig)
    print("saved fig_anatomy")


def distribution(r: dict, out: Path, lang: str) -> None:
    """Per-crossing arrival gap: share of crossings at each loss level."""
    T = TEXT[lang]
    bins = np.array(r["histogram"]["bins_pp"])
    mids = (bins[:-1] + bins[1:]) / 2
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.2), sharey=True, sharex=True)
    for ax, cfg, title in ((axes[0], DRIFT, T["collab"]), (axes[1], "local", T["local"])):
        for g in ("0", "1", "2"):
            c = np.array(r["histogram"]["counts"][f"{g}|{cfg}"], dtype=float)
            ax.plot(mids, 100 * c / c.sum(), color=GROUP_COLOUR[g], lw=2.0 if g == "2" else 1.2,
                    drawstyle="steps-mid", label=T["groups"][g])
        ax.axvline(10, color=INK2, lw=0.8, ls=":")
        share = r["distribution"][f"2|{cfg}"]["share_above_pp"]["10"]["mean"]
        ax.text(11, 0.95, T["above"].format(v=share),
                transform=ax.get_xaxis_transform(), color=SERIES[1], fontsize=7, va="top")
        ax.set_xlabel(T["gap"])
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlim(-30, 40)
    axes[0].set_ylabel(T["share"])
    axes[0].legend(fontsize=6.3, loc="upper left")
    save(fig, out, "fig_gap_distribution")


def duration(r: dict, out: Path, lang: str) -> None:
    """How long the vehicle stays degraded, and how long it stays at all."""
    T = TEXT[lang]
    times = [0, 30, 60, 120]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.2))
    ax = axes[0]
    for cfg, colour, label in ((DRIFT, SERIES[2], T["collab"][4:]), ("local", SERIES[0], T["local"][4:])):
        for name, ls, lw in (("all", "-", 2.0), ("leaving night", "--", 1.0), ("entering night", ":", 1.0)):
            d = r["still_degraded"][f"2|{name}|{cfg}"]
            y = [d[f"above10_pct_{t}"]["mean"] for t in times]
            ax.plot(times, y, color=colour, ls=ls, lw=lw, marker="o" if name == "all" else None, markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.5, label=label if name == "all" else None)
    ax.plot([], [], color=INK2, ls="--", lw=1.0, label=T["leaving"])
    ax.plot([], [], color=INK2, ls=":", lw=1.0, label=T["entering"])
    ax.set_xticks(times)
    ax.set_xlabel(T["time"])
    ax.set_ylabel(T["still"])
    ax.set_ylim(0, 100)
    ax.set_title(T["dur_a"], fontsize=8, color=INK, loc="left")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.legend(fontsize=6.0, loc="upper right", handlelength=1.6)
    ax = axes[1]
    s, p = r["stay_cdf"]["s"], r["stay_cdf"]["pct_shorter"]
    ax.plot(s, p, color=INK, lw=1.6)
    for t in (30, 60, 120):
        v = r["stays_shorter_than_pct"][str(t)]["mean"]
        ax.plot([t, t], [0, v], color=GRID, lw=0.8)
        ax.scatter([t], [v], s=14, color=SERIES[1], zorder=3)
        ax.text(t * 1.12, v - 3, f"{_fmt(lang, v, 0)}%", fontsize=6.8, color=SERIES[1], va="top")
    ax.set_xscale("log")
    ax.set_xlim(1, 3600)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 10, 30, 60, 120, 600, 3600])
    ax.set_xticklabels(["1", "10", "30", "60", "120", "600", "3600"])
    ax.set_xlabel(T["stay"])
    ax.set_ylabel(T["shorter"])
    ax.set_title(T["dur_b"], fontsize=8, color=INK, loc="left")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    save(fig, out, "fig_duration")


def classes(r: dict, out: Path, lang: str) -> None:
    """Per-class arrival gap per ordered lighting change (collaborating vehicles)."""
    T = TEXT[lang]
    L = T["light"]
    rows = [("night", "day"), ("night", "dusk"), ("day", "night"), ("dusk", "night"), ("day", "dusk"), ("dusk", "day")]
    keys = ["pedestrian", "car", "truck", "traffic light", "traffic sign", "macro"]
    m = np.array([[r["classes"][f"{a}->{b}"][k]["mean"] for k in keys] for a, b in rows])
    same = np.mean([[r["classes"][f"{a}->{a}"][k]["mean"] for k in keys] for a in ("day", "dusk", "night")], axis=0)
    m = np.vstack([m, same])
    labels = [f"{L[a]} → {L[b]}" for a, b in rows] + [T["same"]]
    cmap = LinearSegmentedColormap.from_list("gap", ["#256abf", "#f4f3ef", "#c2410c"])
    fig, ax = plt.subplots(figsize=(COL_W * 1.25, 2.6))
    im = ax.imshow(m, cmap=cmap, norm=TwoSlopeNorm(vcenter=0, vmin=-28, vmax=28), aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, _fmt(lang, m[i, j], 0), ha="center", va="center", fontsize=6.5,
                    color="white" if abs(m[i, j]) > 16 else INK, fontweight="bold" if j == 5 else None)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(T["classes"], fontsize=6.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=6.8)
    ax.axvline(4.5, color="white", lw=2)
    ax.axhline(5.5, color="white", lw=2)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    cb.set_label(T["cbar"], fontsize=6.5)
    cb.outline.set_visible(False)
    save(fig, out, "fig_class_gap")


def mitigation(m: dict, out: Path, lang: str) -> None:
    """Strategies on the impact view: gain by lighting change, and the day vs. night time course."""
    T = TEXT[lang]
    variants = ["cache_nominal", "severity_nominal", "partial_nominal", "provenance_nominal"]
    colours = {"full_nominal": INK, "local": MUTED, "cache_nominal": "#008300", "severity_nominal": SERIES[3],
               "partial_nominal": SERIES[4], "provenance_nominal": SERIES[0]}
    fig, axes = plt.subplots(1, 2, figsize=(COL_W * 2, 2.6), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    width = 0.19
    for k, v in enumerate(variants):
        for g in range(3):
            d = m["vs_full"][f"group {g}|{v}"]["dest_acc_60"]
            x = g + (k - 1.5) * width
            lo, hi = d["ci95_blocks"]
            ax.bar(x, d["mean"], width * 0.9, color=colours[v], label=T["strategies"][v] if g == 0 else None)
            ax.plot([x, x], [lo, hi], color=INK2, lw=0.8)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_xticks(range(3))
    ax.set_xticklabels([T["groups"][str(g)] for g in range(3)])
    ax.set_ylabel(T["gain"])
    ax.set_title(T["mit_a"], fontsize=8, color=INK, loc="left")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.0, loc="upper left", handlelength=1.2)
    ax = axes[1]
    x_before, times = -25, [0, 30, 60, 120]
    for v in ["local", "partial_nominal", "full_nominal", "severity_nominal", "provenance_nominal", "cache_nominal"]:
        d = m["levels"][f"group 2|{v}"]
        y = [d["before_acc"]["mean"]] + [d[f"dest_acc_{t}"]["mean"] for t in times]
        ax.plot([x_before] + times, y, color=colours[v], lw=2.0 if v == "full_nominal" else 1.3, marker="o",
                markersize=3, markeredgecolor="white", markeredgewidth=0.5, label=T["strategies"][v])
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xticks([x_before] + times)
    ax.set_xticklabels([T["before"]] + [str(t) for t in times])
    ax.set_xlabel(T["time"])
    ax.set_ylabel(T["dest_acc"])
    ax.set_title(T["mit_b"], fontsize=8, color=INK, loc="left")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.legend(fontsize=5.8, loc="lower right", ncol=2, handlelength=1.4)
    save(fig, out, "fig_mitigation_impact")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lang", choices=sorted(TEXT), default="en")
    parser.add_argument("--corrected", action="store_true",
                        help="use the impact characterization of the corrected campaign (parked cars switched off)")
    args = parser.parse_args()
    if args.corrected:
        r = json.loads((args.root / "artifacts/vehicular/corrected_analysis.json").read_text())["secondary"]["impact"]
    else:
        r = json.loads((args.root / "artifacts/vehicular/impact/impact_analysis.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    if args.lang == "pt":
        plt.rcParams["axes.formatter.use_locale"] = False
    for f in (anatomy, distribution, duration, classes):
        f(r, args.out, args.lang)
    mpath = args.root / ("artifacts/vehicular/impact/impact_mitigation_corrected.json" if args.corrected
                         else "artifacts/vehicular/impact/impact_mitigation.json")
    if mpath.is_file():
        mitigation(json.loads(mpath.read_text()), args.out, args.lang)


if __name__ == "__main__":
    main()
