"""BDD100K detection-frame index for the proposed object-crop task.

This indexes valid boxes and split/domain metadata. Pixel decoding, crop
transforms and region-pool selection require the actual data and are not
claimed by this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .config import save_json, sha256


CATEGORIES = (
    "pedestrian", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle", "traffic light", "traffic sign",
)


def split_video(video_id: str, seed: int, validation_fraction: float) -> str:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0,1)")
    key = hashlib.sha256(f"{seed}|{video_id}".encode()).digest()
    value = int.from_bytes(key[:8], "big") / 2**64
    return "validation" if value < validation_fraction else "train"


def build_index(train_labels: Path, train_images: Path, heldout_labels: Path,
                heldout_images: Path, output: Path, *, seed: int,
                validation_fraction: float = 0.1,
                min_box_width: float = 8.0,
                min_box_height: float = 8.0) -> dict:
    """Split official train by video; reserve annotated official val as test."""
    if min_box_width <= 0 or min_box_height <= 0:
        raise ValueError("Minimum box dimensions must be positive")
    source_files = {"train_labels": train_labels, "heldout_labels": heldout_labels}
    records = []
    video_splits = {}
    counts = Counter()
    image_hashes = {}
    for source_name, labels_path, images_dir in (
        ("train", train_labels, train_images),
        ("heldout", heldout_labels, heldout_images),
    ):
        frames = json.loads(labels_path.read_text())
        if not isinstance(frames, list):
            raise ValueError(f"{labels_path} must contain a list of frames")
        for frame in frames:
            name = frame["name"]
            video_id = frame.get("videoName") or Path(name).stem
            split = ("test" if source_name == "heldout" else
                     split_video(video_id, seed, validation_fraction))
            prior_split = video_splits.setdefault(video_id, split)
            if prior_split != split:
                raise ValueError(f"Video {video_id} crosses dataset splits")
            image_path = images_dir / name
            if not image_path.resolve().is_relative_to(images_dir.resolve()):
                raise ValueError(f"Image path escapes dataset directory: {name}")
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            image_hashes.setdefault(image_path, sha256(image_path))
            attributes = frame.get("attributes") or {}
            for index, label in enumerate(frame.get("labels") or []):
                category = label.get("category")
                if category not in CATEGORIES:
                    counts["unsupported_category"] += 1
                    continue
                box = label.get("box2d")
                if not box:
                    counts["missing_box"] += 1
                    continue
                coords = [float(box[key]) for key in ("x1", "y1", "x2", "y2")]
                width, height = coords[2] - coords[0], coords[3] - coords[1]
                if (not all(map(math.isfinite, coords)) or
                        width < min_box_width or height < min_box_height):
                    counts["small_or_invalid_box"] += 1
                    continue
                sample_id = hashlib.sha256(
                    f"{video_id}|{name}|{label.get('id', index)}|{index}".encode()
                ).hexdigest()[:24]
                records.append({
                    "schema_version": 1, "sample_id": sample_id,
                    "video_id": video_id, "frame_name": name,
                    "image_path": str(image_path), "split": split,
                    "image_sha256": image_hashes[image_path],
                    "category": category, "class_id": CATEGORIES.index(category),
                    "weather": attributes.get("weather", "undefined"),
                    "scene": attributes.get("scene", "undefined"),
                    "timeofday": attributes.get("timeofday", "undefined"),
                    "x1": coords[0], "y1": coords[1],
                    "x2": coords[2], "y2": coords[3],
                })
                counts[split] += 1
    sample_ids = [record["sample_id"] for record in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate crop sample IDs")
    schema = pa.schema([
        ("schema_version", pa.int16()), ("sample_id", pa.string()),
        ("video_id", pa.string()), ("frame_name", pa.string()),
        ("image_path", pa.string()), ("image_sha256", pa.string()),
        ("split", pa.string()),
        ("category", pa.string()), ("class_id", pa.int16()),
        ("weather", pa.string()), ("scene", pa.string()),
        ("timeofday", pa.string()), ("x1", pa.float32()),
        ("y1", pa.float32()), ("x2", pa.float32()), ("y2", pa.float32()),
    ])
    records.sort(key=lambda row: (row["split"], row["video_id"],
                                  row["frame_name"], row["sample_id"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records, schema=schema), output,
                   compression="zstd")
    return {
        "schema_version": 1, "task": "proposed BDD100K object-crop classification",
        "annotation_sha256": {name: sha256(path) for name, path in source_files.items()},
        "image_dirs": {"train": str(train_images), "heldout": str(heldout_images)},
        "split_seed": seed, "validation_fraction": validation_fraction,
        "minimum_box_width": min_box_width,
        "minimum_box_height": min_box_height,
        "class_vocabulary": list(CATEGORIES),
        "video_counts": dict(Counter(video_splits.values())),
        "crop_counts": dict(counts),
        "domain_counts": {
            attribute: dict(Counter(row[attribute] for row in records))
            for attribute in ("weather", "scene", "timeofday")
        },
        "output_sha256": sha256(output),
        "status": "metadata/crop index only; pixel transforms and regional mapping pending",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-labels", required=True, type=Path)
    parser.add_argument("--train-images", required=True, type=Path)
    parser.add_argument("--heldout-labels", required=True, type=Path)
    parser.add_argument("--heldout-images", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    report = build_index(args.train_labels, args.train_images,
                         args.heldout_labels, args.heldout_images,
                         args.output, seed=args.seed)
    save_json(args.output.with_suffix(".manifest.json"), report)
    print(f"Indexed {sum(report['crop_counts'].get(split, 0) for split in ('train', 'validation', 'test'))} crops")


if __name__ == "__main__":
    main()
