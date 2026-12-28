import hashlib
import json
import types

import numpy as np
import pytest
from PIL import Image

from src import models

FRAC_CFG = {"size": 384, "mean": list(models.IMAGENET_MEAN), "std": list(models.IMAGENET_STD), "temperature": 1.5,
            "threshold": 0.4, "refer_below_confidence": 0.8}


class FakeSession:
    """Stands in for onnxruntime.InferenceSession: same input name and output names as the released models."""

    def __init__(self, outputs, expect_shape):
        self.outputs, self.expect_shape, self.seen = outputs, expect_shape, None

    def get_outputs(self):
        return [types.SimpleNamespace(name=k) for k in self.outputs]

    def run(self, _names, feeds):
        x = feeds["image"]
        assert x.dtype == np.float32 and x.shape == self.expect_shape
        self.seen = x
        return [self.outputs[k] for k in self.outputs]


def _img(w=300, h=200, value=128):
    return Image.fromarray(np.full((h, w, 3), value, np.uint8))


def test_cxr_input_and_calibration():
    x = models.cxr_input(_img())
    assert x.shape == (1, 3, 224, 224)
    np.testing.assert_allclose(x[0, :, 0, 0], [(128 / 255 - m) / s for m, s in zip(models.IMAGENET_MEAN, models.IMAGENET_STD)], rtol=1e-5)
    p = models.cxr_calibrate(np.full(14, 0.5))  # logit 0 -> sigmoid(b)
    np.testing.assert_allclose(p, 1 / (1 + np.exp(-models.CXR_B)))
    assert np.all(np.diff(models.cxr_calibrate(np.array([[0.1] * 14, [0.9] * 14]))[:, 0]) > 0)


def test_cxr_predict_sorted_and_cam():
    raw = np.linspace(0.05, 0.95, 14, dtype=np.float32)[None]
    s = FakeSession({"probs": raw, "cams": np.random.default_rng(0).random((1, 14, 7, 7), dtype=np.float32)}, (1, 3, 224, 224))
    r = models.cxr_predict(s, _img())
    probs = [row["probability"] for row in r["rows"]]
    assert probs == sorted(probs, reverse=True) and len(probs) == 14
    assert {row["finding"] for row in r["rows"]} == set(models.CXR_LABELS)
    ov = models.cam_overlay(_img(), r["cams"][0])
    assert ov.size == (448, 448) and ov.mode == "RGB"


def test_fracture_letterbox_and_verdict():
    x = models.fracture_input(_img(400, 200, 255), FRAC_CFG)
    assert x.shape == (1, 3, 384, 384)
    white = (1 - models.IMAGENET_MEAN[0]) / models.IMAGENET_STD[0]; black = -models.IMAGENET_MEAN[0] / models.IMAGENET_STD[0]
    assert x[0, 0, 0, 0] == pytest.approx(black, abs=1e-5)       # padding above the image
    assert x[0, 0, 192, 192] == pytest.approx(white, abs=1e-5)   # image in the middle
    assert models.fracture_verdict(0.0, FRAC_CFG)["kind"] == "refer"           # p = 0.5, unsure
    assert models.fracture_verdict(6.0, FRAC_CFG)["kind"] == "fracture"
    assert models.fracture_verdict(-6.0, FRAC_CFG)["kind"] == "none"
    s = FakeSession({"logit": np.array([[3.0]], np.float32)}, (1, 3, 384, 384))
    v = models.fracture_predict(s, _img(), FRAC_CFG)
    assert v["probability"] == pytest.approx(1 / (1 + np.exp(-2.0)))


def test_jersey_letterbox_padding():
    x, box = models.jersey_input(_img(768, 384, 128))
    assert x.shape == (1, 3, 384, 384) and box["scale"] == 0.5 and (box["pad_x"], box["pad_y"]) == (0, 96)
    assert x[0, 0, 0, 0] == pytest.approx((114 / 255 - 0.5) / 0.25, abs=1e-5)


def test_jersey_decode_one_peak_back_to_original_pixels():
    m = 96
    heat = np.full((1, 1, m, m), -10.0, np.float32); heat[0, 0, 40, 30] = 3.0
    wh = np.zeros((1, 2, m, m), np.float32); wh[0, :, 40, 30] = (10, 20)
    off = np.zeros((1, 2, m, m), np.float32); off[0, :, 40, 30] = (0.5, 0.25)
    box = {"scale": 0.5, "pad_x": 0, "pad_y": 96}
    d = models.jersey_decode(heat, wh, off, box, top_k=1)[0]
    assert d["score"] == pytest.approx(1 / (1 + np.exp(-3)))
    cx, cy = 30.5, 40.25
    assert d["x1"] == pytest.approx(((cx - 5) * 4 - 0) / 0.5) and d["y2"] == pytest.approx(((cy + 10) * 4 - 96) / 0.5)
    s = FakeSession({"heatmap": heat, "wh": wh, "offset": off}, (1, 3, 384, 384))
    dets = models.jersey_predict(s, _img(768, 384))
    assert dets[0]["score"] == pytest.approx(d["score"])
    assert models.draw_boxes(_img(768, 384), dets, 0.35).size == (768, 384)


def test_fetch_uses_cache(tmp_path):
    (tmp_path / "w.onnx").write_bytes(b"x")
    assert models.fetch("https://example.invalid/a/w.onnx", tmp_path) == tmp_path / "w.onnx"


def test_fetch_checks_the_pinned_sha256(tmp_path):
    src = tmp_path / "src"; src.mkdir(); (src / "m.onnx").write_bytes(b"weights")
    good = hashlib.sha256(b"weights").hexdigest()
    url = (src / "m.onnx").as_uri()
    assert models.fetch(url, tmp_path / "c1", good).read_bytes() == b"weights"
    with pytest.raises(models.ModelFileError):
        models.fetch(url, tmp_path / "c2", "0" * 64)
    assert not (tmp_path / "c2" / "m.onnx").exists()          # a bad download is not kept
    (tmp_path / "c1" / "m.onnx").write_bytes(b"tampered")
    with pytest.raises(models.ModelFileError):
        models.fetch(url, tmp_path / "c1", good)                # nor trusted after a change on disk


def test_model_file_uses_the_lock(tmp_path, monkeypatch):
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"jersey/model": {"revision": "abc123def4567890", "sha256": "f" * 64}}))
    monkeypatch.setattr(models, "LOCK", lock)
    seen = {}
    monkeypatch.setattr(models, "fetch", lambda url, cache, sha=None: seen.update(url=url, cache=cache, sha=sha) or cache)
    models.model_file("jersey", "model", tmp_path)
    assert seen["url"] == "https://huggingface.co/spaces/MHkhan50/jersey-number-detection/resolve/abc123def4567890/jerseynet.onnx"
    assert seen["cache"] == tmp_path / "abc123def456" and seen["sha"] == "f" * 64
    monkeypatch.setattr(models, "LOCK", tmp_path / "missing.json")
    models.model_file("fracture", "config", tmp_path)
    assert "/resolve/main/config.json" in seen["url"] and seen["sha"] is None


def test_load_image_applies_exif_orientation(tmp_path):
    img = Image.new("RGB", (40, 20), (200, 30, 30))
    exif = Image.Exif(); exif[0x0112] = 6                      # "rotate 90 clockwise", as phones write it
    path = tmp_path / "phone.jpg"; img.save(path, exif=exif)
    assert models.load_image(path).size == (20, 40)


def test_xray_guard_tells_grey_from_colour():
    grey = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64), dtype=np.uint8)).convert("RGB")
    assert models.looks_like_xray(grey)
    assert not models.looks_like_xray(Image.new("RGB", (64, 64), (40, 160, 60)))


LEAF_META = {"classes": ["Apple leaf", "Apple Scab Leaf", "Tomato leaf", "Tomato Septoria leaf spot"],
             "healthy": ["Apple leaf", "Tomato leaf"], "crops": ["apple", "apple", "tomato", "tomato"],
             "thresholds": {"90%": 0.7, "80%": 0.5}, "policies": {"90%": {"acc_answered": 0.9}, "80%": {"acc_answered": 0.8}}}


def test_leaf_input_resize_and_crop():
    x = models.leaf_input(_img(600, 300))
    assert x.shape == (1, 3, 256, 256)
    np.testing.assert_allclose(x[0, :, 0, 0], [(128 / 255 - m) / s for m, s in zip(models.IMAGENET_MEAN, models.IMAGENET_STD)], rtol=1e-5)


def test_leaf_advice_levels_and_crop():
    r = models.leaf_advice([0.02, 0.03, 0.05, 0.90], LEAF_META)
    assert r["level"] == "confident" and r["headline"] == "Tomato Septoria leaf spot" and r["crop"] == "tomato"
    assert r["healthy_probability"] == pytest.approx(0.07)
    assert models.leaf_advice([0.1, 0.6, 0.2, 0.1], LEAF_META)["level"] == "probably"
    assert models.leaf_advice([0.3, 0.3, 0.2, 0.2], LEAF_META)["headline"] == "Not sure: ask an agronomist"
    assert models.leaf_pretty("Apple leaf", LEAF_META) == "Apple: healthy leaf"
    s = FakeSession({"probs": np.array([[0.02, 0.03, 0.05, 0.90]], np.float32)}, (1, 3, 256, 256))
    assert models.leaf_predict(s, _img(), LEAF_META)["level"] == "confident"


def test_leaf_meta_parses_js(tmp_path, monkeypatch):
    (tmp_path / "meta.js").write_text("export const META = " + json.dumps(LEAF_META) + ";\n")
    monkeypatch.setattr(models, "CACHE", tmp_path)
    monkeypatch.setattr(models, "fetch", lambda url, cache=tmp_path, sha=None: tmp_path / url.split("/")[-1])
    assert models.leaf_meta()["thresholds"]["90%"] == 0.7


# ---- fracture detector (the same cases as the project's browser tests, space/test_core.mjs)
def test_yolo_letterbox_matches_ultralytics_rounding():
    x, p = models.yolo_letterbox(_img(373, 1000), 640)
    assert x.shape == (1, 3, 640, 640) and p["left"] == 200 and p["top"] == 0
    assert x[0, 0, 0, 0] == pytest.approx(114 / 255) and x[0, 0, 320, 320] == pytest.approx(128 / 255, abs=1e-6)


def test_decode_yolo_maps_back_and_clips():
    _, p = models.yolo_letterbox(_img(1000, 2000), 640)           # r = 0.32, left = 160
    out = np.zeros((1, 5, 3), np.float32)
    out[0, :, 0] = [320, 320, 64, 64, 0.9]; out[0, 4, 1] = 0.1
    b = models.decode_yolo(out, p, 0.25)
    assert len(b) == 1
    assert b[0]["x1"] == pytest.approx((288 - 160) / 0.32, abs=1e-3) and b[0]["y2"] == pytest.approx(352 / 0.32, abs=1e-3)
    _, p = models.yolo_letterbox(_img(100, 100), 640)
    c = models.decode_yolo(np.array([[[5], [5], [40], [40], [0.8]]], np.float32), p, 0.25)[0]
    assert c["x1"] == 0 and c["y1"] == 0


def test_iou_and_nms():
    a = {"x1": 0, "y1": 0, "x2": 10, "y2": 10}
    assert models.iou(a, a) == 1 and models.iou(a, {"x1": 20, "y1": 20, "x2": 30, "y2": 30}) == 0
    assert models.iou(a, {"x1": 5, "y1": 0, "x2": 15, "y2": 10}) == pytest.approx(1 / 3)
    k = models.nms([{**a, "score": 0.5}, {"x1": 1, "y1": 0, "x2": 11, "y2": 10, "score": 0.9},
                    {"x1": 50, "y1": 50, "x2": 60, "y2": 60, "score": 0.3}], 0.7)
    assert [b["score"] for b in k] == [0.9, 0.3]


def test_fracture_boxes_end_to_end():
    class Det:
        def get_inputs(self):
            return [types.SimpleNamespace(name="images")]

        def run(self, _names, feeds):
            assert feeds["images"].shape == (1, 3, 640, 640)
            out = np.zeros((1, 5, 2), np.float32)
            out[0, :, 0] = [320, 320, 64, 64, 0.9]; out[0, :, 1] = [322, 320, 64, 64, 0.6]   # overlapping duplicate
            return [out]
    boxes = models.fracture_boxes(Det(), _img(640, 640), {"imgsz": 640, "box_score_min": 0.25, "nms_iou": 0.7})
    assert len(boxes) == 1 and boxes[0]["score"] == pytest.approx(0.9)
    assert models.draw_fracture_boxes(_img(640, 640), boxes).size == (640, 640)


def test_detector_named_in_config():
    assert models.detector_spec({"detector": {"file": "yolo11s_fracatlas.onnx"}}) == ("model", "MHkhan50/fracatlas-convnext-tiny", "yolo11s_fracatlas.onnx")
