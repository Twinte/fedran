# EXPLORATORY (validation pools, warm models; no simulation): cost of candidate labelling-rule changes.
mkdir -p artifacts/work3/strength
CUDA_VISIBLE_DEVICES=1 nice -n 19 $PY - <<'P'
import json, numpy as np, torch
from pathlib import Path
from pilot.core import SmallCNN, normalise
from vehicular.config import input_path
from vehicular.main_run import evaluate, warm_cache, warm_state
from vehicular.most import load_main_config
from vehicular.schedule import keyed_seed
C = [0, 2, 3, 8, 9]
NAME = {0: "ped", 2: "car", 3: "truck", 8: "light", 9: "sign"}
MAPS = {"M1 truck->car": {3: 2}, "M2 ped->car": {0: 2}, "M3 light->sign": {8: 9}, "M4 swap ped<->truck": {0: 3, 3: 0},
        "M5 swap light<->sign": {8: 9, 9: 8}, "M6 swap car<->truck": {2: 3, 3: 2}, "M7 swap car<->sign": {2: 9, 9: 2},
        "M8 cycle ped>car>truck>light>sign>ped": {0: 2, 2: 3, 3: 8, 8: 9, 9: 0}}
config, source = load_main_config(Path("configs/vehicular/main_most_shared.json"))
warm, out_root = config["main"]["warmup"], input_path(source, config["output_dir"])
pool_dir = Path("artifacts/vehicular/main_most/bdd/pools")
dev = "cuda"; model = SmallCNN().to(dev)
DOMAINS = ["city_day", "city_dusk", "city_night", "res_day", "res_dusk", "res_night"]
res = {}
for d in DOMAINS:
    z = np.load(pool_dir / f"{d}_val.npz"); x = normalise(torch.as_tensor(z["images"], device=dev, dtype=torch.float32) / 255)
    y0 = torch.as_tensor(z["labels"].astype(np.int64), device=dev)
    for seed in (1, 2, 3):
        st = warm_state(keyed_seed(seed, "warm", d) % 2**31, None, steps=int(warm["steps"]), batch=int(warm["batch_size"]),
                        lr=float(warm["learning_rate"]), device=dev, cache=warm_cache(out_root, d, seed, warm), sampler=warm.get("sampler", "uniform"))
        base = evaluate(model, st, {"x": x, "y": y0})
        for m, mp in MAPS.items():
            y = y0.clone()
            for a, b in mp.items(): y[y0 == a] = b
            r = evaluate(model, st, {"x": x, "y": y})
            present = [c for c in C if r["class_count"][c] > 0]
            mac = lambda q: 100 * np.mean([q["class_correct"][c] / q["class_count"][c] for c in present])
            sup = [c for c in C if base["class_count"][c] > 0]
            mac0 = 100 * np.mean([base["class_correct"][c] / base["class_count"][c] for c in sup])
            share = 100 * float(sum((y0 == a).sum() for a in mp) / len(y0))
            res.setdefault(m, {}).setdefault(d, []).append({"acc_drop": 100 * (base["accuracy"] - r["accuracy"]),
                                                            "macro_drop": mac0 - mac(r), "label_share": share})
print(f"{'map':40s} " + " ".join(f"{d:>17s}" for d in DOMAINS) + "   (macro drop pp / labels changed %)")
summary = {}
for m in MAPS:
    cells = []
    for d in DOMAINS:
        md = np.mean([v["macro_drop"] for v in res[m][d]]); sh = np.mean([v["label_share"] for v in res[m][d]])
        cells.append(f"{md:6.1f} / {sh:5.1f}%  ")
        summary.setdefault(m, {})[d] = {"macro_drop_pp": md, "acc_drop_pp": np.mean([v["acc_drop"] for v in res[m][d]]), "label_share_pct": sh}
    print(f"{m:40s} " + " ".join(cells))
json.dump({"maps": {m: {str(k): v for k, v in mp.items()} for m, mp in MAPS.items()}, "summary": summary},
          open("artifacts/work3/strength/strength_candidates.json", "w"), indent=1, default=float)
P
