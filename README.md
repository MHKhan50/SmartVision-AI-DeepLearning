# SmartVision

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25137034.svg)](https://doi.org/10.5281/zenodo.25137034)
[![tests](https://github.com/MHKhan50/SmartVision-AI-DeepLearning/actions/workflows/tests.yml/badge.svg)](https://github.com/MHKhan50/SmartVision-AI-DeepLearning/actions/workflows/tests.yml)

**Four of my trained image models in one local dashboard**: a chest X-ray classifier for 14 findings, a bone
fracture check, a jersey-number detector and a leaf-disease classifier. Each page runs the released ONNX export of one research project, with
that project's own preprocessing, calibration and decision rules, on your computer with ONNX Runtime.

**Research use only.** The two X-ray models are not medical devices and give no diagnosis.

| Page | Model | Output | Project, results and paper |
|---|---|---|---|
| Chest X-ray: 14 findings | DenseNet121, NIH ChestX-ray14 (patient-wise split) | Platt-calibrated probability for each finding, shown against its NIH prevalence; class activation map per finding | [lung-disease-classification](https://github.com/MHKhan50/lung-disease-classification) |
| Fracture check | ConvNeXt-Tiny, FracAtlas | Temperature-scaled fracture probability, validation threshold, and "unsure: refer" when confidence is below the project's cut-off | [fracatlas-fracture-benchmark](https://github.com/MHKhan50/fracatlas-fracture-benchmark) |
| Jersey numbers | JerseyNet, a centre-point detector trained from scratch | Boxes around jersey numbers with an adjustable threshold (default 0.35, chosen on validation images) | [jersey-number-detection](https://github.com/MHKhan50/jersey-number-detection) |
| Leaf disease | EfficientNet-B0, three seeds averaged, PlantDoc | Crop and disease, named only above confidence levels set on test photos; otherwise "ask an agronomist" | [smart-farming-advisory-agents](https://github.com/MHKhan50/smart-farming-advisory-agents) |
| Image quality | none | Size, brightness, contrast and colour means, with a local history | this repository |

Images never leave the computer. The model weights are downloaded once from the
projects' Hugging Face pages into `~/.cache/smartvision` (change with `SMARTVISION_CACHE`).

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py               # opens http://localhost:8501
```

## Code

| File | Role |
|---|---|
| `src/models.py` | Download and cache, preprocessing, calibration and decoding for the four models |
| `src/vision.py`, `src/history.py` | Image-quality statistics and their local history |
| `app.py` | Streamlit dashboard |
| `tests/` | Preprocessing, calibration, the fracture and leaf decision rules and the jersey decoder, against stand-in sessions with the released models' input and output names |

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The preprocessing reproduces each project's browser demo (Pillow bilinear resizing, the same letterboxing and
padding, the same normalisation), so the probabilities and boxes here should match those demos for the same image.

## Limitations

- Each model is only as good as its project's evaluation. The accuracy, calibration and failure cases are reported
  in the linked repositories, not re-measured here.
- The X-ray models were trained on public research datasets (NIH ChestX-ray14, FracAtlas). Images from other
  hospitals, scanners or patient groups can shift their calibration, and the "unsure: refer" rules were set on those
  datasets' validation images.
- The jersey and leaf models were trained on small public datasets (hundreds to a few thousand images). Expect
  misses on unusual camera angles, lighting or crops.
- The dashboard runs one image at a time on the CPU. It is a demonstration and review tool, not a batch or clinical
  system.

## How to cite

```bibtex
@software{hussain2026smartvision,
  author  = {Hussain, Muzammal},
  title   = {{SmartVision: a local dashboard for four trained image models (chest X-ray findings, fracture check, jersey numbers, leaf disease)}},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/MHKhan50/SmartVision-AI-DeepLearning}
}
```

## Licence

MIT for this code. Each model keeps the licence and dataset terms of its own project.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
