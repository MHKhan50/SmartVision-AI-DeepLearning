import csv
import json

import numpy as np
from PIL import Image

from src import cli, models
from tests.test_models import FRAC_CFG, LEAF_META, FakeSession


class FakeDetector(FakeSession):
    def get_inputs(self):
        return [type("I", (), {"name": "images"})()]

    def run(self, _names, feeds):
        return [np.zeros((1, 5, 10), np.float32)]  # no box above the score floor


def _write(tmp_path, name, value=128, colour=False):
    a = np.full((120, 160, 3), value, np.uint8)
    if colour:
        a[..., 0] = 250; a[..., 2] = 10
    p = tmp_path / name
    Image.fromarray(a).save(p)
    return p


def _runner():
    m = models.JERSEY_SIZE // models.JERSEY_STRIDE
    heat = np.full((1, 1, m, m), -9, np.float32); heat[0, 0, 10, 12] = 4
    return cli.Runner({
        "chest": lambda: FakeSession({"probs": np.linspace(0.05, 0.95, 14, dtype=np.float32)[None],
                                      "cams": np.ones((1, 14, 7, 7), np.float32)}, (1, 3, 224, 224)),
        "fracture": lambda: FakeSession({"logit": np.array([[3.0]], np.float32)}, (1, 3, 384, 384)),
        "fracture_config": lambda: {"classifier": FRAC_CFG, "detector": {"imgsz": 640, "box_score_min": 0.25, "nms_iou": 0.7}},
        "detector": lambda: FakeDetector({}, None),
        "jersey": lambda: FakeSession({"heatmap": heat, "wh": np.full((1, 2, m, m), 4, np.float32),
                                       "offset": np.zeros((1, 2, m, m), np.float32)}, (1, 3, 384, 384)),
        "leaf": lambda: FakeSession({"probs": np.array([[0.02, 0.03, 0.05, 0.90]], np.float32)}, (1, 3, 256, 256)),
        "leaf_meta": lambda: LEAF_META,
    })


def test_finds_images_in_folders_in_order(tmp_path):
    (tmp_path / "sub").mkdir()
    _write(tmp_path, "b.png"); _write(tmp_path / "sub", "a.jpg"); (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in cli.find_images([str(tmp_path)])] == ["b.png", "a.jpg"]


def test_chest_batch_to_csv_with_maps(tmp_path):
    _write(tmp_path, "grey.png"); _write(tmp_path, "photo.png", colour=True)
    out, maps = tmp_path / "out" / "chest.csv", tmp_path / "maps"
    assert cli.main(["chest", str(tmp_path), "--out", str(out), "--overlays", str(maps)], runner=_runner()) == 0
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 2 and set(models.CXR_LABELS) <= set(rows[0])
    assert {r["xray_check"] for r in rows} == {"ok", "colour image: not an X-ray"}
    assert float(rows[0]["probability_1"]) >= float(rows[0]["probability_2"])
    assert len(list(maps.glob("*_chest.png"))) == 2


def test_fracture_leaf_and_jersey_to_json(tmp_path):
    img = _write(tmp_path, "x.png")
    for task, key in [("fracture", "verdict"), ("leaf", "level"), ("jersey", "numbers")]:
        out = tmp_path / f"{task}.json"
        assert cli.main([task, str(img), "--out", str(out)], runner=_runner()) == 0
        row = json.loads(out.read_text())[0]
        assert row["image"].endswith("x.png") and key in row
    assert json.loads((tmp_path / "leaf.json").read_text())[0]["level"] == "confident"
    assert json.loads((tmp_path / "jersey.json").read_text())[0]["numbers"] == 1


def test_bad_image_is_reported_not_fatal(tmp_path, capsys):
    _write(tmp_path, "ok.png"); (tmp_path / "broken.png").write_bytes(b"not an image")
    assert cli.main(["leaf", str(tmp_path)], runner=_runner()) == 2
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert any("error" in r for r in lines) and any(r.get("level") for r in lines)
