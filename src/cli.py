"""Batch use of the four SmartVision models from the command line, without the dashboard.

    python -m src.cli chest   scans/            --out chest.csv --overlays chest_maps/
    python -m src.cli fracture hand1.png hand2.png --out fracture.json
    python -m src.cli jersey  match_photos/     --threshold 0.35 --overlays boxes/
    python -m src.cli leaf    field_photos/     --out leaf.csv

Each image gets one row with the same decision rules as the dashboard (calibrated probabilities, the fracture
"refer when unsure" rule, the leaf confidence levels, the X-ray colour check). Results go to a CSV or JSON file
named by --out, or are printed as JSON lines. With --overlays the activation map, fracture boxes or jersey boxes
are saved next to each other as PNG files. Research use only; the X-ray models give no diagnosis.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable, Iterable

from src import models

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TASKS = ("chest", "fracture", "jersey", "leaf")


def find_images(paths: Iterable[str]) -> list[Path]:
    """Files as given, and every image inside the folders given (recursively), in a stable order."""
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES and f.is_file())
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(p)
    return out


class Runner:
    """Loads each model once, on first use. Tests pass stand-in sessions and configs through `loaders`."""

    def __init__(self, loaders: dict[str, Callable] | None = None):
        default = {
            "chest": lambda: models.session("chest_xray"),
            "fracture": lambda: models.session("fracture"),
            "fracture_config": models.fracture_full_config,
            "detector": models.detector_session,
            "jersey": lambda: models.session("jersey"),
            "leaf": lambda: models.session("leaf"),
            "leaf_meta": models.leaf_meta,
        }
        self._loaders = {**default, **(loaders or {})}
        self._cache: dict = {}

    def get(self, name: str):
        if name not in self._cache:
            self._cache[name] = self._loaders[name]()
        return self._cache[name]

    def run(self, task: str, img, top: int = 3, threshold: float = models.JERSEY_DEFAULT_THRESHOLD, boxes: bool = True):
        """Returns (row for the results file, overlay image or None)."""
        if task == "chest":
            r = models.cxr_predict(self.get("chest"), img)
            row = {"xray_check": "ok" if models.looks_like_xray(img) else "colour image: not an X-ray"}
            for i, f in enumerate(r["rows"][:top], 1):
                row[f"finding_{i}"], row[f"probability_{i}"] = f["finding"], round(f["probability"], 4)
            for f in sorted(r["rows"], key=lambda f: models.CXR_LABELS.index(f["finding"])):
                row[f["finding"]] = round(f["probability"], 4)
            best = r["rows"][0]["finding"]
            return row, models.cam_overlay(img, r["cams"][models.CXR_LABELS.index(best)])
        if task == "fracture":
            full = self.get("fracture_config")
            v = models.fracture_predict(self.get("fracture"), img, full["classifier"])
            row = {"xray_check": "ok" if models.looks_like_xray(img) else "colour image: not an X-ray",
                   "verdict": v["kind"], "probability": round(v["probability"], 4), "confidence": round(v["confidence"], 4),
                   "threshold": v["threshold"], "refer_below": v["refer_below"]}
            found = models.fracture_boxes(self.get("detector"), img, full["detector"]) if boxes else []
            row["boxes"] = len(found)
            row["box_list"] = json.dumps([{k: round(b[k], 1) if k != "score" else round(b[k], 3) for k in b} for b in found])
            return row, models.draw_fracture_boxes(img, found) if found else None
        if task == "jersey":
            dets = [d for d in models.jersey_predict(self.get("jersey"), img) if d["score"] >= threshold]
            row = {"threshold": threshold, "numbers": len(dets),
                   "box_list": json.dumps([{k: round(v, 1) if k != "score" else round(v, 3) for k, v in d.items()} for d in dets])}
            return row, models.draw_boxes(img, dets, threshold)
        if task == "leaf":
            a = models.leaf_predict(self.get("leaf"), img, self.get("leaf_meta"))
            row = {"level": a["level"], "answer": a["headline"], "crop": a["crop"], "crop_probability": round(a["crop_probability"], 4),
                   "healthy_probability": round(a["healthy_probability"], 4)}
            for i, t in enumerate(a["top"][:top], 1):
                row[f"class_{i}"], row[f"probability_{i}"] = t["class"], round(t["probability"], 4)
            return row, None
        raise ValueError(f"unknown task {task!r}; choose from {', '.join(TASKS)}")


def write_rows(rows: list[dict], out: Path | None) -> None:
    if out is None:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".json":
        out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None, runner: Runner | None = None) -> int:
    ap = argparse.ArgumentParser(prog="smartvision", description="Run a SmartVision model on many images. Research use only.")
    ap.add_argument("task", choices=TASKS, help="chest (14 X-ray findings), fracture, jersey (numbers) or leaf (disease)")
    ap.add_argument("paths", nargs="+", help="image files or folders (searched recursively)")
    ap.add_argument("--out", type=Path, help="results file: .csv or .json (default: JSON lines on the screen)")
    ap.add_argument("--overlays", type=Path, help="folder for activation maps and boxes drawn on the images")
    ap.add_argument("--top", type=int, default=3, help="how many top findings or classes to list (default 3)")
    ap.add_argument("--threshold", type=float, default=models.JERSEY_DEFAULT_THRESHOLD, help="jersey box threshold (default 0.35)")
    ap.add_argument("--no-boxes", action="store_true", help="fracture: skip the YOLO11s detector")
    a = ap.parse_args(argv)

    images = find_images(a.paths)
    if not images:
        print("No images found.", file=sys.stderr)
        return 1
    runner = runner or Runner()
    rows, failed = [], 0
    for path in images:
        try:
            img = models.load_image(path)
            row, overlay = runner.run(a.task, img, top=a.top, threshold=a.threshold, boxes=not a.no_boxes)
        except models.ModelFileError:
            raise
        except Exception as e:  # one unreadable image must not stop a batch
            failed += 1
            rows.append({"image": str(path), "error": f"{type(e).__name__}: {e}"})
            continue
        rows.append({"image": str(path), **row})
        if a.overlays and overlay is not None:
            a.overlays.mkdir(parents=True, exist_ok=True)
            overlay.save(a.overlays / f"{path.stem}_{a.task}.png")
    write_rows(rows, a.out)
    print(f"{len(images) - failed} of {len(images)} images done" + (f"; results in {a.out}" if a.out else ""), file=sys.stderr)
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
