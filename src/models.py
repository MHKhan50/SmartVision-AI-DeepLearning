"""The three trained image models behind the dashboard, run locally with ONNX Runtime.

Each model is the released ONNX export of one of the author's research projects; the weights are downloaded once from
Hugging Face into a local cache. Pre- and post-processing reproduce each project's own pipeline (the same steps as its
browser demo), so the numbers here should match those demos.

  chest_xray  DenseNet121 on NIH ChestX-ray14: 14 findings, Platt-calibrated per finding, with class activation maps
              (github.com/MHKhan50/lung-disease-classification)
  fracture    ConvNeXt-Tiny on FracAtlas: fracture yes/no with temperature scaling, a validation threshold and a
              "refer" rule when unsure (github.com/MHKhan50/fracatlas-fracture-benchmark)
  jersey      JerseyNet, a centre-point detector trained from scratch: boxes around jersey numbers
              (github.com/MHKhan50/jersey-number-detection)

Research use only. The two X-ray models are not medical devices and give no diagnosis.
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HF = "https://huggingface.co"
CACHE = Path(os.environ.get("SMARTVISION_CACHE", Path.home() / ".cache" / "smartvision"))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

FILES = {
    "chest_xray": {"model": f"{HF}/spaces/MHkhan50/chest-xray-14-findings/resolve/main/chest_xray_densenet121.onnx"},
    "fracture": {"model": f"{HF}/MHkhan50/fracatlas-convnext-tiny/resolve/main/convnext_tiny_fracatlas.onnx",
                 "config": f"{HF}/MHkhan50/fracatlas-convnext-tiny/resolve/main/config.json"},
    "jersey": {"model": f"{HF}/spaces/MHkhan50/jersey-number-detection/resolve/main/jerseynet.onnx"},
}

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
def fetch(url: str, cache: Path = CACHE) -> Path:
    """Download a file once into the cache and return its path."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.split("/")[-1]
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as fh:
            while chunk := r.read(1 << 20):
                fh.write(chunk)
        tmp.rename(path)
    return path


def session(name: str):
    import onnxruntime as ort
    return ort.InferenceSession(str(fetch(FILES[name]["model"])), providers=["CPUExecutionProvider"])


def fracture_config() -> dict:
    return json.loads(fetch(FILES["fracture"]["config"]).read_text())["classifier"]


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
