import json

import pyarrow.parquet as pq
import pytest

from vehicular.bdd import build_index


def test_bdd_crop_index_keeps_video_derivatives_in_one_split(tmp_path):
    train_images = tmp_path / "train"
    heldout_images = tmp_path / "heldout"
    train_images.mkdir()
    heldout_images.mkdir()
    for name in ("a1.jpg", "a2.jpg", "b.jpg"):
        (train_images / name).write_bytes(b"fixture")
    (heldout_images / "c.jpg").write_bytes(b"fixture")

    def frame(name, video, category="car", width=30):
        return {"name": name, "videoName": video,
                "attributes": {"weather": "clear", "scene": "city street",
                               "timeofday": "daytime"},
                "labels": [{"id": name, "category": category,
                            "box2d": {"x1": 1, "y1": 2,
                                      "x2": 1 + width, "y2": 32}}]}

    train_labels = tmp_path / "train.json"
    heldout_labels = tmp_path / "heldout.json"
    train_labels.write_text(json.dumps([frame("a1.jpg", "a"),
                                        frame("a2.jpg", "a"),
                                        frame("b.jpg", "b", width=2)]))
    heldout_labels.write_text(json.dumps([frame("c.jpg", "c")]))
    output = tmp_path / "pools.parquet"
    report = build_index(train_labels, train_images, heldout_labels,
                         heldout_images, output, seed=3)
    rows = pq.read_table(output).to_pylist()
    assert len(rows) == 3
    assert rows[0]["sample_id"] != rows[1]["sample_id"]
    assert len({row["split"] for row in rows if row["video_id"] == "a"}) == 1
    assert next(row for row in rows if row["video_id"] == "c")["split"] == "test"
    assert report["crop_counts"]["small_or_invalid_box"] == 1


def test_bdd_index_rejects_video_leakage(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"fixture")
    frame = [{"name": "a.jpg", "videoName": "same", "labels": []}]
    train = tmp_path / "train.json"
    heldout = tmp_path / "heldout.json"
    train.write_text(json.dumps(frame))
    heldout.write_text(json.dumps(frame))
    with pytest.raises(ValueError, match="crosses dataset splits"):
        build_index(train, images, heldout, images, tmp_path / "out.parquet",
                    seed=1)
