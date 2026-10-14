"""SHIFT (synthetic, CARLA) object crops and candidate domains: step 0 of the SHIFT study.

Feasibility check, no learning runs. The discrete front-camera set (10 fps
videos, one mp4 per sequence) is indexed from its 2D boxes, every `stride`-th
frame is cut once into a crop bank of `size` x `size` squares (same geometry as
the BDD100K crops, `crops.square_box`), and candidate domains are formed from
the per-sequence conditions (time of day x weather). Only annotations,
metadata and, in `shift_step0`, a frozen ImageNet encoder are used.

Splits mirror the BDD100K index: official train split by sequence into train
and validation with a keyed hash; official val is the test split.
Video frame i is annotation frameIndex i (official devkit numbering); the
videos carry one extra trailing frame, which is never used.

SHIFT boxes come from the simulator and include hidden objects. Visibility is
the share of box pixels whose semantic id belongs to the object (vehicle id 10;
pedestrian id 4 for pedestrians and riders). In the 10 fps semseg videos the
ids went through an RGB->YUV conversion that merges neighbouring ids
(pedestrian/pole, traffic light/static, traffic sign/wall), so traffic lights
and signs cannot be cut from them and pedestrian visibility counts poles too.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .bdd import split_video
from .config import save_json, sha256
from .crops import keyed_rank, square_box

CATEGORIES = ("pedestrian", "car", "truck", "bus", "motorcycle", "bicycle")
NUMERIC = ("sun_altitude_angle", "cloudiness", "precipitation", "fog_density", "fog_distance")
SOURCES = (("train", "train"), ("heldout", "val"))


def _set_dir(root: Path, folder: str) -> Path:
    return root / "discrete" / "videos" / folder / "front"


def build_index(root: Path, output: Path, *, seed: int, validation_fraction: float = 0.1,
                stride: int = 10, min_box: float = 8.0) -> dict:
    if stride < 1 or min_box <= 0:
        raise ValueError("stride must be >= 1 and min_box positive")
    records, counts, splits = [], Counter(), {}
    for source, folder in SOURCES:
        labels = _set_dir(root, folder) / "det_2d.json"
        frames = json.loads(labels.read_text())["frames"]
        for frame in frames:
            counts[f"{source}_frames"] += 1
            if frame["frameIndex"] % stride:
                continue
            video = frame["videoName"]
            split = "test" if source == "heldout" else split_video(video, seed, validation_fraction)
            if splits.setdefault(video, split) != split:
                raise ValueError(f"Sequence {video} crosses splits")
            attributes = frame["attributes"]
            for index, label in enumerate(frame.get("labels") or []):
                if label.get("category") not in CATEGORIES:
                    counts["unsupported_category"] += 1
                    continue
                box = label["box2d"]
                x1, y1, x2, y2 = (float(box[key]) for key in ("x1", "y1", "x2", "y2"))
                if x2 - x1 < min_box or y2 - y1 < min_box:
                    counts["small_box"] += 1
                    continue
                track = f"{video}|{label.get('id', index)}"
                records.append({
                    "sample_id": hashlib.sha256(
                        f"{video}|{frame['frameIndex']}|{track}|{index}".encode()).hexdigest()[:24],
                    "video_id": video, "source": source, "frame_index": int(frame["frameIndex"]),
                    "track_id": track, "split": split, "category": label["category"],
                    "class_id": CATEGORIES.index(label["category"]),
                    "timeofday": attributes["timeofday_fine"], "weather": attributes["weather_fine"],
                    "town": attributes["town"],
                    **{key: float(attributes[key]) for key in NUMERIC},
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                })
        del frames
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(records), output)
    manifest = {
        "schema_version": 1, "seed": seed, "validation_fraction": validation_fraction,
        "stride": stride, "min_box": min_box, "classes": list(CATEGORIES),
        "label_files": {source: sha256(_set_dir(root, folder) / "det_2d.json")
                        for source, folder in SOURCES},
        "counts": dict(counts), "crops": len(records),
        "sequences": dict(Counter(splits.values())),
        "crops_by_split": dict(Counter(row["split"] for row in records)),
        "index_sha256": sha256(output),
    }
    save_json(output.with_suffix(".manifest.json"), manifest)
    return manifest


def _tar_members(tar_path: Path) -> dict[str, tuple[int, int]]:
    with tarfile.open(tar_path) as archive:
        return {Path(member.name).stem: (member.offset_data, member.size)
                for member in archive if member.isfile() and member.name.endswith(".mp4")}


OWN_IDS = {"car": (10,), "truck": (10,), "bus": (10,), "pedestrian": (4,),
           "motorcycle": (4, 10), "bicycle": (4, 10)}


def _read(path: str, offset: int, length: int) -> bytes:
    with open(path, "rb") as handle:
        handle.seek(offset)
        return handle.read(length)


def visibility(semantic: np.ndarray, row: dict) -> float:
    height, width = semantic.shape
    x1, y1 = max(int(round(row["x1"])), 0), max(int(round(row["y1"])), 0)
    x2, y2 = min(int(round(row["x2"])), width), min(int(round(row["y2"])), height)
    patch = semantic[y1:y2, x1:x2]
    return float(np.isin(patch, OWN_IDS[row["category"]]).mean()) if patch.size else 0.0


def _crop_video(args: tuple) -> list[tuple[int, np.ndarray, float]]:
    import av
    image_tar, image_member, semseg_tar, semseg_member, wanted, size, context = args
    last = max(wanted)
    out = []
    with av.open(io.BytesIO(_read(image_tar, *image_member))) as images, \
            av.open(io.BytesIO(_read(semseg_tar, *semseg_member))) as semantics:
        for index, (frame, labels) in enumerate(zip(images.decode(video=0),
                                                    semantics.decode(video=0))):
            if index in wanted:
                image = frame.to_image()
                semantic = labels.to_ndarray(format="rgb24")[..., 0]
                for position, row in wanted[index]:
                    crop = image.crop(square_box(row, context, *image.size)).resize(
                        (size, size), resample=2)  # PIL BILINEAR, as in crops.py
                    out.append((position, np.asarray(crop, dtype=np.uint8).transpose(2, 0, 1),
                                visibility(semantic, row)))
            if index >= last:
                break
    if len(out) != sum(len(items) for items in wanted.values()):
        raise ValueError(f"Missing frames in {image_tar}@{image_member[0]}")
    return out


def build_bank(root: Path, index_file: Path, output: Path, *, size: int = 32,
               context: float = 0.1, workers: int = 16) -> dict:
    """Crops of every index row, in index order, as a uint8 (N, 3, size, size) .npy,
    plus the visibility of each box (`<output>.visibility.npy`)."""
    table = pq.read_table(index_file, columns=["source", "video_id", "frame_index", "category",
                                               "x1", "y1", "x2", "y2"]).to_pylist()
    bank = np.lib.format.open_memmap(output, mode="w+", dtype=np.uint8,
                                     shape=(len(table), 3, size, size))
    visible = np.full(len(table), np.nan, dtype=np.float32)
    for source, folder in SOURCES:
        image_tar, semseg_tar = _set_dir(root, folder) / "img.tar", _set_dir(root, folder) / "semseg.tar"
        image_members, semseg_members = _tar_members(image_tar), _tar_members(semseg_tar)
        by_video: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
        for position, row in enumerate(table):
            if row["source"] == source:
                by_video[row["video_id"]][row["frame_index"]].append((position, row))
        missing = sorted(set(by_video) - (set(image_members) & set(semseg_members)))
        if missing:
            raise FileNotFoundError(f"{len(missing)} sequences missing from {folder} archives")
        tasks = [(str(image_tar), image_members[video], str(semseg_tar), semseg_members[video],
                  dict(wanted), size, context) for video, wanted in sorted(by_video.items())]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(_crop_video, tasks, chunksize=4):
                for position, array, share in result:
                    bank[position] = array
                    visible[position] = share
    if np.isnan(visible).any():
        raise ValueError(f"{np.isnan(visible).sum()} bank rows not filled")
    bank.flush()
    visibility_file = output.with_suffix(".visibility.npy")
    np.save(visibility_file, visible)
    report = {"schema_version": 1, "index_sha256": sha256(index_file), "rows": len(table),
              "size": size, "context": context, "bank_sha256": sha256(output),
              "visibility_sha256": sha256(visibility_file),
              "visibility_below_0.2": float((visible < 0.2).mean())}
    save_json(output.with_suffix(".manifest.json"), report)
    return report


def select(rows: list[dict], *, name: str, split: str, where: dict, seed: int,
           per_track: int, max_crops: int, visible: np.ndarray | None = None,
           min_visibility: float = 0.0) -> list[int]:
    """Row positions matching `where` in `split` with visibility >= `min_visibility`:
    at most `per_track` crops per object track (consecutive frames show the same
    object), keyed-hash order."""
    chosen = [i for i, row in enumerate(rows) if row["split"] == split
              and (visible is None or visible[i] >= min_visibility) and all(
        row[key] in (value if isinstance(value, list) else [value]) for key, value in where.items())]
    chosen.sort(key=lambda i: keyed_rank(seed, name, rows[i]["sample_id"]))
    kept, per = [], Counter()
    for i in chosen:
        if per[rows[i]["track_id"]] < per_track:
            per[rows[i]["track_id"]] += 1
            kept.append(i)
    return kept[:max_crops]


def write_pool(bank: np.ndarray, rows: list[dict], positions: list[int], target: Path) -> dict:
    np.savez(target, images=bank[np.sort(positions)],
             labels=np.array([rows[i]["class_id"] for i in np.sort(positions)], dtype=np.int16),
             sample_ids=np.array([rows[i]["sample_id"] for i in np.sort(positions)]),
             videos=np.array([rows[i]["video_id"] for i in np.sort(positions)]))
    return {"crops": len(positions), "videos": len({rows[i]["video_id"] for i in positions}),
            "tracks": len({rows[i]["track_id"] for i in positions}),
            "class_counts": dict(Counter(rows[i]["category"] for i in positions)),
            "file": target.name, "sha256": sha256(target)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    index = sub.add_parser("index")
    bank = sub.add_parser("bank")
    for command in (index, bank):
        command.add_argument("--root", required=True, type=Path)
        command.add_argument("--index", required=True, type=Path)
    index.add_argument("--seed", type=int, default=20261013)
    index.add_argument("--stride", type=int, default=10)
    bank.add_argument("--output", required=True, type=Path)
    bank.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.command == "index":
        print(json.dumps(build_index(args.root, args.index, seed=args.seed, stride=args.stride),
                         indent=1))
    else:
        print(json.dumps(build_bank(args.root, args.index, args.output, workers=args.workers),
                         indent=1))


if __name__ == "__main__":
    main()
