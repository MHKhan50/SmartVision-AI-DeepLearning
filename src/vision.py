import numpy as np

def analyse_image(image):
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    return {
        "width": int(image.width),
        "height": int(image.height),
        "brightness": round(float(gray.mean()), 4),
        "contrast": round(float(gray.std()), 4),
        "red_mean": round(float(arr[:, :, 0].mean()), 4),
        "green_mean": round(float(arr[:, :, 1].mean()), 4),
        "blue_mean": round(float(arr[:, :, 2].mean()), 4),
        "note": "Basic pixel statistics only; no object recognition is performed."
    }
