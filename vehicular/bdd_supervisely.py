"""Convert the Dataset Ninja / Supervisely BDD100K export to BDD-style frames.

The acquired copy is not the official Detection 2020 JSON. This adapter makes
the conversion explicit so that `bdd.build_index` can consume it:

* only rectangle geometries become box2d labels; lane and drivable-area
  geometries are dropped and counted;
* class titles are mapped to the official detection vocabulary
  (person->pedestrian, bike->bicycle, motor->motorcycle);
* image-level weather/scene/timeofday tags become frame attributes;
* `videoName` is the recording-session prefix of the image name (the part
  before the first hyphen). Grouping by this prefix is stricter than grouping
  by image, so near-identical frames of one session cannot straddle splits.

Equivalence with Detection 2020 boxes is not claimed.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from pathlib import Path

from .config import save_json, sha256


CLASS_MAP = {
    "person": "pedestrian", "rider": "rider", "car": "car", "truck": "truck",
    "bus": "bus", "train": "train", "motor": "motorcycle", "bike": "bicycle",
    "traffic light": "traffic light", "traffic sign": "traffic sign",
}
DROPPED_CLASSES = {"drivable area", "lane"}
ATTRIBUTE_TAGS = ("weather", "scene", "timeofday")


def session_of(image_name: str) -> str:
    stem = Path(image_name).stem
    session, separator, _ = stem.partition("-")
    if not separator or not session:
        raise ValueError(f"Unexpected BDD image name: {image_name}")
    return session


def _object_flags(obj: dict) -> dict:
    for tag in obj.get("tags") or []:
        if tag.get("name") == "attributes" and tag.get("value"):
            value = tag["value"]
            parsed = value if isinstance(value, dict) else ast.literal_eval(value)
            return {"occluded": bool(parsed.get("occluded", False)),
                    "truncated": bool(parsed.get("truncated", False))}
    return {}


def convert_annotation(image_name: str, annotation: dict, counts: Counter) -> dict:
    attributes = {tag["name"]: tag.get("value") for tag in annotation.get("tags") or []
                  if tag.get("name") in ATTRIBUTE_TAGS}
    labels = []
    for obj in annotation.get("objects") or []:
        title = obj.get("classTitle")
        if title in DROPPED_CLASSES:
            counts["dropped_non_detection_class"] += 1
            continue
        if title not in CLASS_MAP:
            counts["unmapped_class"] += 1
            continue
        if obj.get("geometryType") != "rectangle":
            counts["non_rectangle_detection_object"] += 1
            continue
        (xa, ya), (xb, yb) = obj["points"]["exterior"]
        labels.append({
            "id": str(obj.get("id")),
            "category": CLASS_MAP[title],
            "box2d": {"x1": float(min(xa, xb)), "y1": float(min(ya, yb)),
                      "x2": float(max(xa, xb)), "y2": float(max(ya, yb))},
            "attributes": _object_flags(obj),
        })
        counts["boxes"] += 1
    counts["frames"] += 1
    return {"name": image_name, "videoName": session_of(image_name),
            "attributes": attributes, "labels": labels}


def convert_split(split_dir: Path, output: Path) -> dict:
    ann_dir, img_dir = split_dir / "ann", split_dir / "img"
    counts: Counter = Counter()
    frames = []
    for ann_file in sorted(ann_dir.iterdir()):
        if not ann_file.name.endswith(".json"):
            continue
        image_name = ann_file.name[:-len(".json")]
        if not (img_dir / image_name).is_file():
            raise FileNotFoundError(img_dir / image_name)
        frames.append(convert_annotation(image_name, json.loads(ann_file.read_text()),
                                         counts))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(frames))
    return {"split_dir": str(split_dir), "frames": len(frames),
            "counts": dict(counts), "output_sha256": sha256(output)}


def drop_overlapping_sessions(train_frames: Path, heldout_frames: Path,
                              output: Path) -> dict:
    """Keep the held-out (official val) split intact; drop train frames whose
    recording session also occurs in held-out, preventing session leakage."""
    train = json.loads(train_frames.read_text())
    heldout_sessions = {frame["videoName"] for frame in json.loads(heldout_frames.read_text())}
    kept = [frame for frame in train if frame["videoName"] not in heldout_sessions]
    dropped_sessions = {frame["videoName"] for frame in train} & heldout_sessions
    output.write_text(json.dumps(kept))
    return {"train_frames_in": len(train), "train_frames_kept": len(kept),
            "train_frames_dropped": len(train) - len(kept),
            "overlapping_sessions": len(dropped_sessions),
            "output_sha256": sha256(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    out = args.output_dir
    report = {"schema_version": 1, "source": "Dataset Ninja / Supervisely BDD100K",
              "class_map": CLASS_MAP, "dropped_classes": sorted(DROPPED_CLASSES),
              "grouping": "recording-session prefix of image name",
              "detection_2020_equivalence": "not claimed"}
    report["train"] = convert_split(args.dataset_root / "train", out / "frames_train_all.json")
    report["heldout"] = convert_split(args.dataset_root / "val", out / "frames_heldout.json")
    report["leakage_filter"] = drop_overlapping_sessions(
        out / "frames_train_all.json", out / "frames_heldout.json",
        out / "frames_train.json")
    save_json(out / "conversion_manifest.json", report)
    print(json.dumps({k: report[k] for k in ("train", "heldout", "leakage_filter")},
                     indent=1))


if __name__ == "__main__":
    main()
