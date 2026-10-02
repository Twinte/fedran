import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from vehicular.crops import materialize, select_pool, square_box


def make_index(tmp_path):
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    image[10:20, 10:20] = 255                     # white square object
    path = tmp_path / "img.jpg"
    Image.fromarray(image).save(path, quality=100)
    rows = []
    for k, (scene, cat) in enumerate([("highway", "car"), ("highway", "bus"),
                                      ("city street", "car"), ("highway", "train")]):
        rows.append({"sample_id": f"s{k}", "video_id": "v", "frame_name": "img.jpg",
                     "image_path": str(path), "split": "train", "category": cat,
                     "scene": scene, "timeofday": "daytime", "weather": "clear",
                     "x1": 10.0, "y1": 10.0, "x2": 20.0, "y2": 20.0})
    index = tmp_path / "index.parquet"
    pq.write_table(pa.Table.from_pylist(rows), index)
    return index, rows


def test_selection_filters_and_is_deterministic(tmp_path):
    _, rows = make_index(tmp_path)
    spec = {"name": "hw", "split": "train", "where": {"scene": "highway"},
            "max_crops": 10, "classes": ["car", "bus"]}
    first = select_pool(rows, spec, seed=1)
    assert {row["sample_id"] for row in first} == {"s0", "s1"}   # train class excluded
    assert first == select_pool(rows, spec, seed=1)
    assert len(select_pool(rows, {**spec, "max_crops": 1}, seed=1)) == 1


def test_square_box_contains_object():
    box = square_box({"x1": 10, "y1": 10, "x2": 30, "y2": 20}, 0.0, 100, 100)
    assert box == (10, 5, 30, 25)


def test_materialize_writes_uint8_crops(tmp_path):
    index, _ = make_index(tmp_path)
    report = materialize(index, [{"name": "hw", "split": "train",
                                  "where": {"scene": "highway"}, "max_crops": 5}],
                         tmp_path / "out", seed=3, size=8, context=0.0,
                         classes=["car", "bus"], workers=1)
    data = np.load(tmp_path / "out" / "hw.npz")
    assert data["images"].shape == (2, 3, 8, 8) and data["images"].dtype == np.uint8
    assert data["images"].mean() > 200            # crop centred on the white square
    assert sorted(data["labels"].tolist()) == [0, 1]
    assert report["pools"]["hw"]["crops"] == 2
