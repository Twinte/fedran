"""Figure for the analytical checks (exploratory): envelope, recovery floor, recovery speed.

    python -m vehicular.analytic_figures --out artifacts/vehicular/figures_analytic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analytic_checks import BDD_CLASSES, macro

CHECKS = "artifacts/vehicular/analytic_checks.json"
THEORY_RUNS = "artifacts/vehicular/main_most_corrected/runs_theory"


def server_pairs(root: Path, h: int = 60):
    inc, none = [], []
    for path in sorted((root / THEORY_RUNS).glob("*/seed1/full_nominal/transitions.jsonl")):
        for line in path.open():
            r = json.loads(line)
            cell = r.get(f"h{h}", {})
            if r.get("status") != "evaluated" or cell.get("censored", True) or not cell["still_in_destination"]:
                continue
            srv = r.get("diag_server", {}).get(f"h{h}")
            if srv is None:
                continue
            pair = (macro(srv["dst"], BDD_CLASSES), macro(cell["destination_after"], BDD_CLASSES),
                    macro(r["destination_arrival"], BDD_CLASSES))
            (inc if cell["incorporations"] >= 1 else none).append(pair)
    return np.array(inc), np.array(none)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    r = json.loads((root / CHECKS).read_text())
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.35))

    # (a) envelope: |arrival gap| vs MMD, campaign cells and warm-model pairs
    a = ax[0]
    probe = r["C1_envelope_warm_probe"]["pairs"]
    a.scatter([p["class_conditional"] for p in probe], [abs(p["loss"]) for p in probe], s=6, c="0.75",
              label="warm models (132 pairs)", zorder=1)
    cells = r["campaign"]["cells"]
    x = np.array([c["mmd_class"] for c in cells])
    y = np.abs([c["gap_arrival_adj"] for c in cells])
    a.scatter(x, y, s=16, c="#1f5fa8", label="crossings, by direction", zorder=2)
    b_hat = float((y / x).max())
    px = np.array([p["class_conditional"] for p in probe])
    py = np.abs([p["loss"] for p in probe])
    b_warm = float((py / px).max())
    grid = np.linspace(0, max(x.max(), px.max()) * 1.05, 50)
    a.plot(grid, b_warm * grid, ls=":", c="0.45", lw=0.9, label=f"max ratio, warm ({b_warm:.0f})")
    a.plot(grid, b_hat * grid, ls="--", c="#1f5fa8", lw=0.9, label=f"max ratio, crossings ({b_hat:.0f})")
    a.set_xlabel("Class-conditional MMD")
    a.set_ylabel("|Arrival gap| (pp)")
    a.set_title("(a) Distance bounds the drop")
    a.set_ylim(0, 45)
    a.legend(frameon=False, loc="upper left")

    # (b) floor: vehicle accuracy in the destination vs the regional model, 60 s
    a = ax[1]
    inc, none = server_pairs(root)
    a.scatter(inc[:, 0], inc[:, 1], s=2, c="#1f5fa8", alpha=0.15, rasterized=True,
              label=f"$\\geq$1 incorporation ({len(inc)})")
    a.scatter(none[:, 0], none[:, 1], s=5, c="#c2491d", alpha=0.6, rasterized=True,
              label=f"none ({len(none)})")
    lo = min(inc[:, :2].min(), none[:, :2].min()) - 1
    hi = max(inc[:, :2].max(), none[:, :2].max()) + 1
    a.plot([lo, hi], [lo, hi], c="0.3", lw=0.8)
    a.set_xlabel("Regional model in destination (%)")
    a.set_ylabel("Vehicle in destination, 60 s (%)")
    a.set_title("(b) Recovery stops at the regional model")
    a.legend(frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.1)

    # (c) speed on SHIFT: excess over the run's own regional model, from the 10 s state,
    #     by destination incorporations (partial incorporation, alpha = 0.3)
    a = ax[2]
    own = r["SHIFT_P3_floors"]["alpha_own_server"]
    for h, marker in (("30", "o"), ("60", "s"), ("120", "^")):
        by_n = own[h]["by_n"]
        n = np.array(sorted(int(k) for k in by_n))
        obs = [by_n[str(k)][1] for k in n]
        a.plot(n, obs, marker=marker, ms=3.5, lw=0.9,
               label=f"SHIFT, {h} s ($\\hat\\alpha$={own[h]['alpha_fitted']:.2f})")
    n = np.arange(0, 13)
    a.plot(n, 0.7 ** n, c="0.3", ls="--", lw=0.9, label="$(1-\\alpha)^N$, $\\alpha$=0.3")
    a.axhline(0, c="0.8", lw=0.6)
    a.set_xlabel("Destination incorporations $N$")
    a.set_ylabel("Excess over regional model")
    a.set_title("(c) Partial incorporation, $\\alpha$ = 0.3")
    a.set_xlim(-0.3, 8.3)
    a.legend(frameon=False, loc="upper right")

    fig.tight_layout(w_pad=1.2)
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"fig_analytic.{ext}", dpi=300)
    print("saved", args.out / "fig_analytic.pdf", "B_hat", round(b_hat, 1), "inc", len(inc), "none", len(none))


if __name__ == "__main__":
    main()
