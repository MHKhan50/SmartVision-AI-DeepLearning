"""Run the four pinned models on the fixed synthetic images and save their outputs as the golden reference.

    python3 tools/make_golden.py

tests/test_golden.py then checks that later runs (new code, new library versions, another computer) give the same
numbers. Re-run this only when a model is deliberately re-released and re-pinned.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import models  # noqa: E402
from tests.golden.inputs import images  # noqa: E402


def outputs() -> dict:
    imgs = images()
    cxr = models.cxr_predict(models.session("chest_xray"), imgs["xray_like"])
    full = models.fracture_full_config()
    frac = models.fracture_predict(models.session("fracture"), imgs["xray_like"], full["classifier"])
    det = models.detector_session()
    x, geo = models.yolo_letterbox(imgs["xray_like"], int(full["detector"]["imgsz"]))
    # all candidates above 0.05, so the check does not depend on one box crossing the 0.25 cut-off
    raw_boxes = models.decode_yolo(det.run(None, {det.get_inputs()[0].name: x})[0], geo, 0.05)
    raw_boxes = sorted(raw_boxes, key=lambda b: -b["score"])[:5]
    dets = models.jersey_predict(models.session("jersey"), imgs["field"])[:5]
    leaf = models.leaf_predict(models.session("leaf"), imgs["field"], models.leaf_meta())
    return {
        "chest_xray": {r["finding"]: r["probability"] for r in cxr["rows"]},
        "fracture": {"probability": frac["probability"], "kind": frac["kind"]},
        "fracture_boxes": raw_boxes,
        "jersey": [{k: d[k] for k in ("score", "x1", "y1", "x2", "y2")} for d in dets],
        "leaf": {"level": leaf["level"], "top": leaf["top"]},
    }


if __name__ == "__main__":
    out = ROOT / "tests/golden/expected.json"
    out.write_text(json.dumps({"lock": models.lock(), "outputs": outputs()}, indent=2) + "\n")
    print(f"wrote {out}")
