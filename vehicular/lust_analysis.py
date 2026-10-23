"""Second scenario (LuST) against MoST: declared comparisons (docs/protocols/lust_freeze.md).

Runs after both frozen analyses of the LuST campaigns exist; it only reads analysis outputs
and readiness reports, so it adds no new fitting.

    python -m vehicular.lust_analysis --out artifacts/vehicular/lust_comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .config import save_json

ANALYSES = {
    "bdd": ("artifacts/vehicular/corrected_analysis.json", "artifacts/vehicular/lust_corrected_analysis.json"),
    "shift": ("artifacts/vehicular/shift_analysis.json", "artifacts/vehicular/shift_lust_analysis.json"),
}
REPORTS = {"most": ("artifacts/vehicular/scenario_report_most.json",),
           "lust": tuple(f"artifacts/vehicular/main_lust{t}_corrected/scenario_report.json"
                         for t in ("", "_traffic43", "_traffic44"))}
SHIFT_META = "artifacts/shift/readiness/metadata.json"
FOG = ("fog", "hfog")


def verdict(analysis: dict) -> dict:
    p = analysis["primary"]
    return {k: p[k] for k in ("decision", "pp_over_span", "ci95_pp_over_span", "p")}


def collaboration_60s(analysis: dict) -> dict:
    sec = analysis["secondary"]
    c = sec.get("collaboration_benefit_absolute") or sec["bdd_comparable"]["secondary"]["collaboration_benefit_absolute"]
    return c["dest_60"]


def paired(reference: dict[str, float], new: dict[str, float]) -> dict:
    """Assignment-by-assignment comparison of primary values (new minus reference)."""
    names = sorted(set(reference) & set(new))
    ref, cur = np.array([reference[a] for a in names]), np.array([new[a] for a in names])
    diff = cur - ref
    n = len(names)
    half = float(stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"n": n, "mean_difference_pp": float(diff.mean()),
            "ci95_mean_difference": [float(diff.mean() - half), float(diff.mean() + half)],
            "pearson_r": float(np.corrcoef(ref, cur)[0, 1]) if n > 2 else float("nan"),
            "differences_pp": {a: float(d) for a, d in zip(names, diff)}}


def fog_asymmetry(values: dict[str, float], meta: dict) -> dict:
    """Mean primary value of assignments with fog only in the residential region minus those with
    fog only in the city-street region (SHIFT direction contrast, paper §Controlled differences)."""
    res = [values[a] for a in values
           if meta[a]["residential_level"] in FOG and meta[a]["city_level"] not in FOG]
    city = [values[a] for a in values
            if meta[a]["city_level"] in FOG and meta[a]["residential_level"] not in FOG]
    return {"fog_only_residential_mean_pp": float(np.mean(res)), "fog_only_city_mean_pp": float(np.mean(city)),
            "contrast_pp": float(np.mean(res) - np.mean(city)), "n": [len(res), len(city)]}


def compare(reference: dict, new: dict, meta: dict | None = None) -> dict:
    out = {"verdict": {"most": verdict(reference), "lust": verdict(new)},
           "assignment_values": paired(reference["primary"]["assignment_values_pp"],
                                       new["primary"]["assignment_values_pp"]),
           "collaboration_benefit_60s": {"most": collaboration_60s(reference), "lust": collaboration_60s(new)}}
    if meta is not None:
        out["fog_asymmetry"] = {"most": fog_asymmetry(reference["primary"]["assignment_values_pp"], meta),
                                "lust": fog_asymmetry(new["primary"]["assignment_values_pp"], meta)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    meta = json.loads((root / SHIFT_META).read_text())["assignments"]
    result = {"protocol": "docs/protocols/lust_freeze.md", "reports": {
        city: [json.loads((root / f).read_text()) for f in files] for city, files in REPORTS.items()}}
    for name, (ref_file, new_file) in ANALYSES.items():
        ref, new = (json.loads((root / f).read_text()) for f in (ref_file, new_file))
        result[name] = compare(ref, new, meta if name == "shift" else None)
    save_json(args.out, result)
    print(json.dumps({k: result[k]["verdict"] for k in ANALYSES}, indent=1))


if __name__ == "__main__":
    main()
