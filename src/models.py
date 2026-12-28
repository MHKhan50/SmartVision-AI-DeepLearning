"""The four trained image models behind the dashboard, run locally with ONNX Runtime.

Each model is the released ONNX export of one of the author's research projects; the weights are downloaded once from
Hugging Face into a local cache. ``models.lock.json`` pins every file to one Hugging Face commit and its SHA-256, so a
changed or damaged file is refused instead of silently changing the results (``tools/pin_models.py`` writes the lock). Pre- and post-processing reproduce each project's own pipeline (the same steps as its
browser demo), so the numbers here should match those demos.

  chest_xray  DenseNet121 on NIH ChestX-ray14: 14 findings, Platt-calibrated per finding, with class activation maps
              (github.com/MHKhan50/lung-disease-classification)
  fracture    ConvNeXt-Tiny on FracAtlas: fracture yes/no with temperature scaling, a validation threshold and a
              "refer" rule when unsure, plus a YOLO11s detector that boxes where the fracture is
              (github.com/MHKhan50/fracatlas-fracture-benchmark)
  jersey      JerseyNet, a centre-point detector trained from scratch: boxes around jersey numbers
              (github.com/MHKhan50/jersey-number-detection)
  leaf        three EfficientNet-B0 seeds on PlantDoc, averaged: crop and leaf disease from a field photo, with
              confidence levels that say when to ask an agronomist (github.com/MHKhan50/smart-farming-advisory-agents)

Research use only. The two X-ray models are not medical devices and give no diagnosis.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HF = "https://huggingface.co"
CACHE = Path(os.environ.get("SMARTVISION_CACHE", Path.home() / ".cache" / "smartvision"))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

LOCK = Path(__file__).with_name("models.lock.json")

# (Hugging Face repo type, repo id, file name) for every file a page needs.
FILES = {
    "chest_xray": {"model": ("space", "MHkhan50/chest-xray-14-findings", "chest_xray_densenet121.onnx")},
    "fracture": {"model": ("model", "MHkhan50/fracatlas-convnext-tiny", "convnext_tiny_fracatlas.onnx"),
                 "config": ("model", "MHkhan50/fracatlas-convnext-tiny", "config.json")},
    "jersey": {"model": ("space", "MHkhan50/jersey-number-detection", "jerseynet.onnx")},
    "leaf": {"model": ("space", "MHkhan50/leaf-check", "plantdoc_effb0_ensemble.onnx"),
             "meta": ("space", "MHkhan50/leaf-check", "meta.js")},
}


class ModelFileError(RuntimeError):
    """A downloaded model file does not match the SHA-256 recorded in models.lock.json."""


def hf_url(kind: str, repo: str, filename: str, revision: str = "main") -> str:
    return f"{HF}/{'spaces/' if kind == 'space' else ''}{repo}/resolve/{revision}/{filename}"


def lock() -> dict:
    """The pinned commit and SHA-256 of each file, keyed "page/part"; empty when the lock has not been written yet."""
    return json.loads(LOCK.read_text()) if LOCK.exists() else {}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def model_file(name: str, part: str, cache: Path | None = None, spec: tuple | None = None) -> Path:
    """Local path of one pinned file, downloaded and checked on first use (spec overrides FILES for files named in a config)."""
    kind, repo, filename = spec or FILES[name][part]
    pin = lock().get(f"{name}/{part}", {})
    revision = pin.get("revision", "main")
    return fetch(hf_url(kind, repo, filename, revision), (cache or CACHE) / revision[:12], pin.get("sha256"))

# Chest X-ray: per-finding Platt parameters fitted on the NIH validation split, and NIH test prevalence
# (from the project's demo/calibration.js).
CXR_LABELS = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax",
              "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural thickening", "Hernia"]
CXR_A = np.array([0.956491, 0.646954, 0.873138, 1.01714, 0.794397, 0.845892, 0.600852, 0.685285, 0.754514, 0.729006,
                  0.589341, 0.636695, 0.625441, 1.279206])
CXR_B = np.array([-1.95478, -3.075491, -2.069135, -1.697224, -2.894288, -2.679809, -3.599821, -2.918106, -3.106821,
                  -3.541789, -3.520247, -3.571142, -3.341388, -3.065776])
CXR_PREVALENCE = np.array([0.1281, 0.0418, 0.182, 0.2388, 0.0683, 0.0634, 0.0217, 0.1041, 0.0709, 0.0361, 0.0427, 0.017,
                           0.0447, 0.0034])

JERSEY_SIZE, JERSEY_STRIDE, JERSEY_PAD, JERSEY_MEAN, JERSEY_STD = 384, 4, 114, 0.5, 0.25
JERSEY_DEFAULT_THRESHOLD = 0.35  # best balance of hits and false alarms on the project's validation images


# ----------------------------------------------------------------------------------------------- download and load
def fetch(url: str, cache: Path = CACHE, expected_sha256: str | None = None) -> Path:
    """Download a file once into the cache and return its path; refuse it if its SHA-256 is not the expected one."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.split("/")[-1]
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as fh:
            while chunk := r.read(1 << 20):
                fh.write(chunk)
        if expected_sha256 and sha256(tmp) != expected_sha256:
            tmp.unlink()
            raise ModelFileError(f"{url} does not match its SHA-256 in models.lock.json; the file was not used")
        tmp.rename(path)
    elif expected_sha256 and sha256(path) != expected_sha256:
        raise ModelFileError(f"{path} was changed after download; delete it to download it again")
    return path


def session(name: str):
    import onnxruntime as ort
    return ort.InferenceSession(str(model_file(name, "model")), providers=["CPUExecutionProvider"])


def fracture_full_config() -> dict:
    return json.loads(model_file("fracture", "config").read_text())


def fracture_config() -> dict:
    return fracture_full_config()["classifier"]


def detector_spec(full_config: dict) -> tuple:
    """The YOLO11s fracture detector is named in the classifier's config.json, in the same Hugging Face repo."""
    kind, repo, _ = FILES["fracture"]["config"]
    return kind, repo, full_config["detector"]["file"]


def detector_session():
    import onnxruntime as ort
    path = model_file("fracture", "detector", spec=detector_spec(fracture_full_config()))
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def load_image(fp) -> Image.Image:
    """Open an upload and apply its EXIF orientation, as a browser does, so phone photos reach the model upright."""
    img = Image.open(fp)
    img = ImageOps.exif_transpose(img) or img
    img.load()
    return img


def colourfulness(img: Image.Image) -> float:
    """Mean spread between the red, green and blue values of each pixel (0 for a grey image, about 0.1+ for a photo)."""
    a = np.asarray(img.convert("RGB").resize((128, 128), Image.BILINEAR), np.float32) / 255.0
    return float((a.max(axis=2) - a.min(axis=2)).mean())


XRAY_MAX_COLOURFULNESS = 0.04


def looks_like_xray(img: Image.Image) -> bool:
    """X-rays are greyscale; a clearly coloured image is not one, so the X-ray pages warn instead of trusting the score."""
    return colourfulness(img) <= XRAY_MAX_COLOURFULNESS


def round_half_up(x: float) -> int:
    """JavaScript Math.round, which the demos use for padding offsets."""
    return int(np.floor(x + 0.5))


# ----------------------------------------------------------------------------------------------- chest X-ray
def cxr_input(img: Image.Image) -> np.ndarray:
    """Grayscale like Pillow's convert("L"), bilinear resize to 224 x 224, three channels, ImageNet normalisation."""
    g = np.asarray(img.convert("L").resize((224, 224), Image.BILINEAR), np.float32) / 255.0
    return np.stack([(g - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)])[None].astype(np.float32)


def cxr_calibrate(raw: np.ndarray) -> np.ndarray:
    q = np.clip(np.asarray(raw, np.float64), 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(CXR_A * np.log(q / (1 - q)) + CXR_B)))


def cxr_predict(sess, img: Image.Image) -> dict:
    out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"image": cxr_input(img)})))
    p = cxr_calibrate(out["probs"][0])
    order = np.argsort(-p)
    rows = [{"finding": CXR_LABELS[k], "probability": float(p[k]), "nih_prevalence": float(CXR_PREVALENCE[k]),
             "times_prevalence": float(p[k] / CXR_PREVALENCE[k])} for k in order]
    return {"rows": rows, "cams": np.asarray(out["cams"][0], np.float32)}


def cam_overlay(img: Image.Image, cam: np.ndarray, size: int = 448, alpha: float = 0.45) -> Image.Image:
    """Class activation map for one finding over the X-ray (bilinear upsampling, ReLU, max-normalised, jet colours)."""
    base = img.convert("L").resize((size, size), Image.BILINEAR).convert("RGB")
    c = np.maximum(np.asarray(Image.fromarray(np.asarray(cam, np.float32)).resize((size, size), Image.BILINEAR)), 0)
    c = c / (c.max() + 1e-8)
    jet = np.stack([np.clip(1.5 - np.abs(4 * c - t), 0, 1) for t in (3, 2, 1)], -1)
    mix = (1 - alpha) * np.asarray(base, np.float32) / 255 + alpha * jet
    return Image.fromarray((np.clip(mix, 0, 1) * 255).astype(np.uint8))


# ----------------------------------------------------------------------------------------------- fracture
def fracture_input(img: Image.Image, cfg: dict) -> np.ndarray:
    """Grayscale; longer side to cfg['size'] keeping the aspect ratio; centred on a black square; ImageNet normalisation."""
    S = int(cfg["size"]); g = img.convert("L"); s = S / max(g.size)
    w, h = max(1, round(g.width * s)), max(1, round(g.height * s))
    canvas = Image.new("L", (S, S))
    canvas.paste(g.resize((w, h), Image.BILINEAR), ((S - w) // 2, (S - h) // 2))
    a = np.asarray(canvas, np.float32) / 255.0
    return np.stack([(a - m) / sd for m, sd in zip(cfg["mean"], cfg["std"])])[None].astype(np.float32)


def fracture_verdict(logit: float, cfg: dict) -> dict:
    p = float(1 / (1 + np.exp(-logit / cfg["temperature"]))); conf = max(p, 1 - p)
    if conf < cfg["refer_below_confidence"]:
        kind = "refer"
    else:
        kind = "fracture" if p >= cfg["threshold"] else "none"
    return {"probability": p, "confidence": conf, "kind": kind, "threshold": float(cfg["threshold"]),
            "refer_below": float(cfg["refer_below_confidence"])}


def fracture_predict(sess, img: Image.Image, cfg: dict) -> dict:
    logit = float(np.asarray(sess.run(None, {"image": fracture_input(img, cfg)})[0]).ravel()[0])
    return fracture_verdict(logit, cfg)


# ----------------------------------------------------------------------------------------------- fracture boxes
def yolo_letterbox(img: Image.Image, size: int):
    """Ultralytics LetterBox as in the project's browser app: longer side to size, grey (114) padding, offsets
    round(d - 0.1), greyscale replicated to three channels, scaled to 0..1."""
    g = img.convert("L"); W, H = g.size
    r = min(size / W, size / H)
    w, h = max(1, round_half_up(W * r)), max(1, round_half_up(H * r))
    left, top = max(0, round_half_up((size - w) / 2 - 0.1)), max(0, round_half_up((size - h) / 2 - 0.1))
    canvas = Image.new("L", (size, size), 114)
    canvas.paste(g.resize((w, h), Image.BILINEAR), (left, top))
    a = np.asarray(canvas, np.float32) / 255.0
    return np.stack([a, a, a])[None].astype(np.float32), {"r": r, "left": left, "top": top, "W": W, "H": H}


def decode_yolo(out, p: dict, min_score: float = 0.25) -> list[dict]:
    """YOLO11 output [1, 5, N] (cx, cy, w, h, score) in letterboxed pixels -> boxes in original pixels, clipped."""
    a = np.asarray(out, np.float32).reshape(5, -1)
    keep = a[4] >= min_score
    cx, cy, w, h, s = (a[k][keep] for k in range(5))
    clip = lambda v, hi: np.clip(v, 0, hi)  # noqa: E731
    x1, x2 = clip((cx - w / 2 - p["left"]) / p["r"], p["W"]), clip((cx + w / 2 - p["left"]) / p["r"], p["W"])
    y1, y2 = clip((cy - h / 2 - p["top"]) / p["r"], p["H"]), clip((cy + h / 2 - p["top"]) / p["r"], p["H"])
    return [{"x1": float(a1), "y1": float(b1), "x2": float(a2), "y2": float(b2), "score": float(sc)}
            for a1, b1, a2, b2, sc in zip(x1, y1, x2, y2, s)]


def iou(a: dict, b: dict) -> float:
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    union = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / union if union > 0 else 0.0


def nms(boxes: list[dict], thr: float = 0.7, max_boxes: int = 10) -> list[dict]:
    keep: list[dict] = []
    for b in sorted(boxes, key=lambda x: -x["score"]):
        if all(iou(k, b) <= thr for k in keep):
            keep.append(b)
        if len(keep) >= max_boxes:
            break
    return keep


def fracture_boxes(sess, img: Image.Image, dcfg: dict) -> list[dict]:
    x, p = yolo_letterbox(img, int(dcfg["imgsz"]))
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    return nms(decode_yolo(out, p, float(dcfg["box_score_min"])), float(dcfg["nms_iou"]))


def draw_fracture_boxes(img: Image.Image, boxes: list[dict]) -> Image.Image:
    from PIL import ImageDraw
    im = img.convert("RGB").copy(); d = ImageDraw.Draw(im); lw = max(2, round(im.width / 300))
    for b in boxes:
        d.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=(200, 16, 46), width=lw)
        d.text((b["x1"] + 4, max(0, b["y1"] - 14)), f"fracture {b['score']:.2f}", fill=(200, 16, 46))
    return im


# ----------------------------------------------------------------------------------------------- jersey numbers
def jersey_input(img: Image.Image):
    """Letterbox to 384 x 384 with grey (114) padding, Pillow bilinear resize, (x/255 - 0.5) / 0.25."""
    rgb = img.convert("RGB"); w, h = rgb.size; S = JERSEY_SIZE
    sc = min(S / w, S / h); nw, nh = max(1, round_half_up(w * sc)), max(1, round_half_up(h * sc))
    px, py = round_half_up((S - nw) / 2), round_half_up((S - nh) / 2)
    canvas = Image.new("RGB", (S, S), (JERSEY_PAD,) * 3)
    canvas.paste(rgb.resize((nw, nh), Image.BILINEAR), (px, py))
    a = (np.asarray(canvas, np.float32) / 255.0 - JERSEY_MEAN) / JERSEY_STD
    return a.transpose(2, 0, 1)[None].astype(np.float32), {"scale": nw / w, "pad_x": px, "pad_y": py}


def jersey_decode(heatmap, wh, offset, box: dict, top_k: int = 100) -> list[dict]:
    """Peaks of the centre heatmap (no 3 x 3 neighbour higher), then box size and sub-cell offset, in original pixels."""
    m = JERSEY_SIZE // JERSEY_STRIDE
    heat = 1 / (1 + np.exp(-np.asarray(heatmap, np.float32).reshape(m, m)))
    wh = np.asarray(wh, np.float32).reshape(2, m, m); off = np.asarray(offset, np.float32).reshape(2, m, m)
    pad = np.pad(heat, 1, constant_values=-np.inf)
    neigh = np.max(np.stack([pad[1 + dy:1 + dy + m, 1 + dx:1 + dx + m] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]), 0)
    ys, xs = np.nonzero(heat >= neigh)
    order = np.argsort(-heat[ys, xs], kind="stable")[:top_k]
    to = lambda v, p: (v * JERSEY_STRIDE - p) / box["scale"]  # noqa: E731
    dets = []
    for i in order:
        y, x = ys[i], xs[i]
        cx, cy = x + off[0, y, x], y + off[1, y, x]
        bw, bh = max(wh[0, y, x], 0), max(wh[1, y, x], 0)
        dets.append({"score": float(heat[y, x]), "x1": float(to(cx - bw / 2, box["pad_x"])), "y1": float(to(cy - bh / 2, box["pad_y"])),
                     "x2": float(to(cx + bw / 2, box["pad_x"])), "y2": float(to(cy + bh / 2, box["pad_y"]))})
    return dets


def jersey_predict(sess, img: Image.Image) -> list[dict]:
    x, box = jersey_input(img)
    out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"image": x})))
    return jersey_decode(out["heatmap"], out["wh"], out["offset"], box)


def draw_boxes(img: Image.Image, dets: list[dict], threshold: float) -> Image.Image:
    from PIL import ImageDraw
    im = img.convert("RGB").copy(); d = ImageDraw.Draw(im); lw = max(2, round(max(im.size) / 300))
    for i, b in enumerate([b for b in dets if b["score"] >= threshold], 1):
        d.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=(31, 95, 191), width=lw)
        d.text((b["x1"] + 3, max(0, b["y1"] - 12)), f"{i} {b['score']:.2f}", fill=(242, 193, 46))
    return im


# ----------------------------------------------------------------------------------------------- leaf disease
LEAF_SHORT, LEAF_SIZE = 288, 256


def leaf_meta() -> dict:
    """Classes, healthy classes, crops, confidence thresholds and their test accuracy, from the Space's meta.js."""
    txt = model_file("leaf", "meta").read_text()
    return json.loads(txt.split("=", 1)[1].strip().rstrip(";"))


def leaf_input(img: Image.Image) -> np.ndarray:
    """torchvision Resize(288) (shorter side, bilinear with antialiasing), CenterCrop(256), ImageNet normalisation."""
    rgb = img.convert("RGB"); w, h = rgb.size
    ow, oh = (LEAF_SHORT, int(LEAF_SHORT * h / w)) if w <= h else (int(LEAF_SHORT * w / h), LEAF_SHORT)
    r = rgb.resize((ow, oh), Image.BILINEAR)
    top, left = int(round((oh - LEAF_SIZE) / 2.0)), int(round((ow - LEAF_SIZE) / 2.0))
    a = np.asarray(r.crop((left, top, left + LEAF_SIZE, top + LEAF_SIZE)), np.float32) / 255.0
    a = (a - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def leaf_pretty(c: str, meta: dict) -> str:
    if c in meta["healthy"]:
        h = c.replace("_", " ", 1)
        h = h[:-5] if h.endswith(" leaf") else h
        return h[:1].upper() + h[1:] + ": healthy leaf"
    t = c.replace("_", " ", 1)
    return t[:1].upper() + t[1:]


def leaf_advice(probs, meta: dict) -> dict:
    """The demo's rule: name the disease at >= the 90% threshold, 'probably' at >= the 80% one, else ask an agronomist."""
    p = np.asarray(probs, np.float64).ravel(); k = int(np.argmax(p)); top = float(p[k])
    th, pol = meta["thresholds"], meta["policies"]
    if top >= th["90%"]:
        level, head = "confident", leaf_pretty(meta["classes"][k], meta)
        note = f"Confident. On clean test photos, answers this confident were right {pol['90%']['acc_answered']:.0%} of the time."
    elif top >= th["80%"]:
        level, head = "probably", "Probably " + leaf_pretty(meta["classes"][k], meta)
        note = f"Fairly confident; confirm with an agronomist. Answers at this level were right about {pol['80%']['acc_answered']:.0%} of the time."
    else:
        level, head, note = "unsure", "Not sure: ask an agronomist", "The model is not confident enough to name a disease for this photo."
    healthy = float(sum(v for c, v in zip(meta["classes"], p) if c in meta["healthy"]))
    crops: dict = {}
    for c, v in zip(meta["crops"], p):
        crops[c] = crops.get(c, 0.0) + float(v)
    crop, crop_p = max(crops.items(), key=lambda kv: kv[1])
    order = np.argsort(-p)
    return {"level": level, "headline": head, "note": note, "crop": {"bell": "bell pepper", "soyabean": "soybean"}.get(crop, crop),
            "crop_probability": crop_p, "healthy_probability": healthy,
            "top": [{"class": leaf_pretty(meta["classes"][i], meta), "probability": float(p[i])} for i in order[:5]]}


def leaf_predict(sess, img: Image.Image, meta: dict) -> dict:
    return leaf_advice(np.asarray(sess.run(None, {"image": leaf_input(img)})[0])[0], meta)
