"""Materialize BDD100K object crops for declared regional pools (M3).

A pool is declared by domain attributes (scene, timeofday, ...), a split and a
maximum crop count. Selection uses only index metadata and a keyed seed, never
learning outcomes. Each crop is a square around the box (enlarged by
`context`), resized to `size` x `size`, stored as uint8 CHW arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from .config import save_json, sha256


def keyed_rank(seed: int, pool: str, sample_id: str) -> int:
    digest = hashlib.sha256(f"{seed}|{pool}|{sample_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def select_pool(rows: list[dict], spec: dict, seed: int) -> list[dict]:
    """Rows matching every attribute in spec['where'] and spec['split'],
    ordered by a keyed hash, truncated to spec['max_crops']."""
    where = spec.get("where", {})
    allowed_classes = set(spec["classes"]) if spec.get("classes") else None
    chosen = [row for row in rows
              if row["split"] == spec["split"]
              and all(row[key] in (value if isinstance(value, list) else [value])
                      for key, value in where.items())
              and (allowed_classes is None or row["category"] in allowed_classes)]
    chosen.sort(key=lambda row: keyed_rank(seed, spec["name"], row["sample_id"]))
    return chosen[:int(spec["max_crops"])]


def square_box(row: dict, context: float, width: int, height: int) -> tuple[int, int, int, int]:
    cx, cy = (row["x1"] + row["x2"]) / 2, (row["y1"] + row["y2"]) / 2
    side = max(row["x2"] - row["x1"], row["y2"] - row["y1"]) * (1 + context)
    left, top = cx - side / 2, cy - side / 2
    box = (int(round(left)), int(round(top)),
           int(round(left + side)), int(round(top + side)))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("Degenerate crop box")
    return box  # may extend outside the image; PIL pads with black


def _crop_image(args: tuple) -> list[tuple[int, np.ndarray]]:
    path, items, context, size = args
    with Image.open(path) as image:
        image = image.convert("RGB")
        out = []
        for position, row in items:
            crop = image.crop(square_box(row, context, *image.size))
            crop = crop.resize((size, size), Image.Resampling.BILINEAR)
            out.append((position, np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1)))
    return out


def materialize(index_file: Path, specs: list[dict], output_dir: Path, *,
                seed: int, size: int, context: float, classes: list[str],
                workers: int = 8) -> dict:
    if size <= 0 or context < 0:
        raise ValueError("size must be positive and context non-negative")
    columns = ["sample_id", "video_id", "frame_name", "image_path", "split",
               "category", "scene", "timeofday", "weather", "x1", "y1", "x2", "y2"]
    rows = pq.read_table(index_file, columns=columns).to_pylist()
    class_id = {name: k for k, name in enumerate(classes)}
    report = {"schema_version": 1, "index_sha256": sha256(index_file),
              "seed": seed, "size": size, "context": context,
              "classes": classes, "pools": {}}
    output_dir.mkdir(parents=True, exist_ok=True)
    seen_names = set()
    for spec in specs:
        if spec["name"] in seen_names:
            raise ValueError(f"Duplicate pool name {spec['name']}")
        seen_names.add(spec["name"])
        chosen = select_pool(rows, {**spec, "classes": classes}, seed)
        if not chosen:
            raise ValueError(f"Pool {spec['name']} is empty")
        by_image: dict[str, list] = defaultdict(list)
        for position, row in enumerate(chosen):
            by_image[row["image_path"]].append((position, row))
        images = np.zeros((len(chosen), 3, size, size), dtype=np.uint8)
        tasks = [(path, items, context, size) for path, items in sorted(by_image.items())]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(_crop_image, tasks, chunksize=64):
                for position, array in result:
                    images[position] = array
        labels = np.array([class_id[row["category"]] for row in chosen], dtype=np.int16)
        target = output_dir / f"{spec['name']}.npz"
        np.savez(target, images=images, labels=labels,
                 sample_ids=np.array([row["sample_id"] for row in chosen]),
                 videos=np.array([row["video_id"] for row in chosen]))
        report["pools"][spec["name"]] = {
            "spec": spec, "crops": len(chosen), "images": len(by_image),
            "videos": len({row["video_id"] for row in chosen}),
            "class_counts": dict(Counter(row["category"] for row in chosen)),
            "file": target.name, "sha256": sha256(target),
        }
    save_json(output_dir / "manifest.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path,
                        help="JSON with index, output_dir, seed, size, context, classes, pools")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    base = args.spec.resolve().parent
    report = materialize((base / spec["index"]).resolve(), spec["pools"],
                         (base / spec["output_dir"]).resolve(),
                         seed=int(spec["seed"]), size=int(spec["size"]),
                         context=float(spec["context"]), classes=spec["classes"],
                         workers=int(spec.get("workers", 8)))
    print({name: item["crops"] for name, item in report["pools"].items()})


if __name__ == "__main__":
    main()
