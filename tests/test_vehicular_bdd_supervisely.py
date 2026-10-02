import json

import pyarrow.parquet as pq

from vehicular.bdd import build_index
from vehicular.bdd_supervisely import (convert_split, drop_overlapping_sessions,
                                       session_of)


def write_split(root, split, images):
    (root / split / "img").mkdir(parents=True)
    (root / split / "ann").mkdir()
    for name, objects in images.items():
        (root / split / "img" / name).write_bytes(b"jpeg")
        (root / split / "ann" / f"{name}.json").write_text(json.dumps({
            "tags": [{"name": "weather", "value": "clear"},
                     {"name": "scene", "value": "highway"},
                     {"name": "timeofday", "value": "night"}],
            "objects": objects}))


def rect(title, x1, y1, x2, y2):
    return {"id": 1, "classTitle": title, "geometryType": "rectangle",
            "points": {"exterior": [[x2, y2], [x1, y1]], "interior": []},
            "tags": [{"name": "attributes",
                      "value": "{'occluded': True, 'truncated': False}"}]}


def test_conversion_maps_classes_and_drops_non_detection(tmp_path):
    write_split(tmp_path, "train", {"s1-a.jpg": [
        rect("person", 0, 0, 20, 40), rect("bike", 5, 5, 30, 30),
        {"id": 2, "classTitle": "lane", "geometryType": "line",
         "points": {"exterior": [[0, 0], [9, 9]], "interior": []}},
        {"id": 3, "classTitle": "car", "geometryType": "polygon",
         "points": {"exterior": [[0, 0], [9, 9], [0, 9]], "interior": []}},
    ]})
    report = convert_split(tmp_path / "train", tmp_path / "frames.json")
    frame = json.loads((tmp_path / "frames.json").read_text())[0]
    assert frame["videoName"] == "s1"
    assert frame["attributes"] == {"weather": "clear", "scene": "highway",
                                   "timeofday": "night"}
    assert [label["category"] for label in frame["labels"]] == ["pedestrian", "bicycle"]
    # reversed corner order is normalized
    assert frame["labels"][0]["box2d"] == {"x1": 0.0, "y1": 0.0, "x2": 20.0, "y2": 40.0}
    assert frame["labels"][0]["attributes"]["occluded"] is True
    assert report["counts"]["dropped_non_detection_class"] == 1
    assert report["counts"]["non_rectangle_detection_object"] == 1


def test_session_leakage_filter_then_index(tmp_path):
    write_split(tmp_path, "train", {"s1-a.jpg": [rect("car", 0, 0, 40, 40)],
                                    "s2-b.jpg": [rect("car", 0, 0, 40, 40)]})
    write_split(tmp_path, "val", {"s1-c.jpg": [rect("car", 0, 0, 40, 40)]})
    convert_split(tmp_path / "train", tmp_path / "train_all.json")
    convert_split(tmp_path / "val", tmp_path / "heldout.json")
    report = drop_overlapping_sessions(tmp_path / "train_all.json",
                                       tmp_path / "heldout.json",
                                       tmp_path / "train.json")
    assert report["train_frames_dropped"] == 1
    assert report["overlapping_sessions"] == 1
    build_index(tmp_path / "train.json", tmp_path / "train" / "img",
                tmp_path / "heldout.json", tmp_path / "val" / "img",
                tmp_path / "index.parquet", seed=1)
    rows = pq.read_table(tmp_path / "index.parquet").to_pylist()
    assert {row["video_id"] for row in rows} == {"s1", "s2"}
    assert {row["split"] for row in rows if row["video_id"] == "s1"} == {"test"}
    assert {row["scene"] for row in rows} == {"highway"}


def test_session_name_validation():
    assert session_of("0000f77c-6257be58.jpg") == "0000f77c"
    try:
        session_of("nohyphen.jpg")
    except ValueError:
        pass
    else:
        raise AssertionError("malformed name accepted")
