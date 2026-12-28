"""Golden test: the real pinned models on fixed images must give the recorded numbers.

Downloads the models (a few hundred MB, cached), so it runs only with SMARTVISION_GOLDEN=1, in the "golden" CI job.
"""
import json
import os
from pathlib import Path

import pytest

from src import models

EXPECTED = Path(__file__).with_name("golden") / "expected.json"

pytestmark = pytest.mark.skipif(os.environ.get("SMARTVISION_GOLDEN") != "1", reason="set SMARTVISION_GOLDEN=1 to download and run the real models")


def test_models_give_the_recorded_outputs():
    assert models.lock(), "src/models.lock.json is missing: run python3 tools/pin_models.py"
    assert EXPECTED.exists(), "tests/golden/expected.json is missing: run python3 tools/make_golden.py"
    exp = json.loads(EXPECTED.read_text())
    assert exp["lock"] == models.lock(), "the models were re-pinned: re-run tools/make_golden.py"
    from tools.make_golden import outputs
    got = outputs()
    for finding, p in exp["outputs"]["chest_xray"].items():
        assert got["chest_xray"][finding] == pytest.approx(p, abs=1e-4), finding
    assert got["fracture"]["probability"] == pytest.approx(exp["outputs"]["fracture"]["probability"], abs=1e-4)
    assert got["fracture"]["kind"] == exp["outputs"]["fracture"]["kind"]
    for g, e in zip(got["fracture_boxes"], exp["outputs"]["fracture_boxes"]):
        assert g["score"] == pytest.approx(e["score"], abs=1e-4)
        for k in ("x1", "y1", "x2", "y2"):
            assert g[k] == pytest.approx(e[k], abs=0.5)
    for g, e in zip(got["jersey"], exp["outputs"]["jersey"]):
        assert g["score"] == pytest.approx(e["score"], abs=1e-4)
        for k in ("x1", "y1", "x2", "y2"):
            assert g[k] == pytest.approx(e[k], abs=0.5)
    assert got["leaf"]["level"] == exp["outputs"]["leaf"]["level"]
    for g, e in zip(got["leaf"]["top"], exp["outputs"]["leaf"]["top"]):
        assert g["class"] == e["class"] and g["probability"] == pytest.approx(e["probability"], abs=1e-4)
