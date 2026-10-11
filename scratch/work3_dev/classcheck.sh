mkdir -p artifacts/work3/classcheck
CUDA_VISIBLE_DEVICES="" nice -n 19 $PY - <<'P'
import pyarrow.parquet as pq, numpy as np, json
from collections import Counter
t = pq.read_table("artifacts/vehicular/main_most/bdd/crop_index.parquet", columns=["video_id","category","class_id","scene","timeofday","weather","split"])
cat, cid, scene, tod, vid = (np.asarray(t[c].to_pylist()) for c in ("category","class_id","scene","timeofday","video_id"))
names = {int(i): c for i, c in zip(cid, cat)}
classes = sorted(names)
out = {"classes": {str(k): names[k] for k in classes}, "by_scene": {}, "by_scene_time": {}}
print("classes:", names)
def row(mask, label):
    n = mask.sum(); c = Counter(cid[mask].tolist()); nv = len(set(vid[mask].tolist()))
    sh = {names[k]: 100 * c.get(k, 0) / max(n, 1) for k in classes}
    print(f"{label:34s} n={n:8d} videos={nv:6d} " + " ".join(f"{names[k][:6]:>6s} {sh[names[k]]:5.2f}" for k in classes))
    return {"n": int(n), "videos": nv, "share_pct": sh, "count": {names[k]: int(c.get(k, 0)) for k in classes}}
for s, n in Counter(scene.tolist()).most_common():
    out["by_scene"][s] = row(scene == s, s)
print()
for s in ("city street", "residential", "highway"):
    for d in ("daytime", "dawn/dusk", "night"):
        out["by_scene_time"][f"{s}|{d}"] = row((scene == s) & (tod == d), f"{s} | {d}")
json.dump(out, open("artifacts/work3/classcheck/bdd_class_support.json", "w"), indent=1)
P
