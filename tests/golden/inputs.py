"""Fixed synthetic test images for the golden tests: no dataset licence needed, identical on every machine."""
import numpy as np
from PIL import Image


def images() -> dict:
    rng = np.random.default_rng(2026)
    y, x = np.mgrid[0:512, 0:400]
    grey = (96 + 80 * np.sin(x / 37.0) * np.cos(y / 53.0) + rng.normal(0, 6, (512, 400))).clip(0, 255).astype(np.uint8)
    xray_like = Image.fromarray(grey).convert("RGB")
    fy, fx = np.mgrid[0:360, 0:480]
    field = np.zeros((360, 480, 3), np.uint8)
    field[..., 1] = (120 + 60 * np.sin(fx / 29.0)).clip(0, 255).astype(np.uint8)
    field[..., 0] = (60 + 40 * np.cos(fy / 41.0)).clip(0, 255).astype(np.uint8)
    field[150:230, 200:260] = (230, 230, 230)
    field[170:210, 215:245] = (20, 20, 20)
    return {"xray_like": xray_like, "field": Image.fromarray(field)}
