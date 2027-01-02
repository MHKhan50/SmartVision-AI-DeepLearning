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
| Fracture check | ConvNeXt-Tiny and a YOLO11s detector, FracAtlas | Temperature-scaled fracture probability, validation threshold, and "unsure: refer" when confidence is below the project's cut-off; boxes where the detector sees a fracture | [fracatlas-fracture-benchmark](https://github.com/MHKhan50/fracatlas-fracture-benchmark) |
| Jersey numbers | JerseyNet, a centre-point detector trained from scratch | Boxes around jersey numbers with an adjustable threshold (default 0.35, chosen on validation images) | [jersey-number-detection](https://github.com/MHKhan50/jersey-number-detection) |
| Leaf disease | EfficientNet-B0, three seeds averaged, PlantDoc | Crop and disease, named only above confidence levels set on test photos; otherwise "ask an agronomist" | [smart-farming-advisory-agents](https://github.com/MHKhan50/smart-farming-advisory-agents) |

Images never leave the computer. The model weights are downloaded once from the
projects' Hugging Face pages into `~/.cache/smartvision` (change with `SMARTVISION_CACHE`). Phone photos are turned
upright from their EXIF orientation first, as a browser does, and the two X-ray pages warn when an image is in colour
and so cannot be an X-ray.

## What the models do

Results of the released models from their own projects (all images from the public test sets, never seen in training).

**Chest X-ray.** Correct findings, false alarms and misses for three findings, with the calibrated probability and the
class activation map the dashboard also shows.

![Chest X-ray cases: found, false alarm and missed, with activation maps](docs/images/chest_xray_cases.png)

**Fracture check.** Fractures found, missed and falsely flagged, and an image the model refers because it is unsure;
green boxes are the radiologists' fracture marks.

![FracAtlas cases: found, missed, false alarm and referred](docs/images/fracture_cases.png)

**Jersey numbers.** Average precision of JerseyNet, trained from scratch, against YOLOv8n and YOLO11n (from scratch and COCO-pretrained) on the project's test images; the pretrained YOLO models stay ahead.

![Jersey number detection: average precision by detector](docs/images/jersey_detectors.png)

**Leaf disease.** Accuracy as the model answers fewer photos and refers the rest: the confidence levels behind
"confident", "probably" and "ask an agronomist".

![Leaf disease: accuracy by share of photos answered](docs/images/leaf_selective_answering.png)

Full results, intervals and the papers are in each linked project.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py               # opens http://localhost:8501
```

## Many images at once

The same models and decision rules run from the command line on files or whole folders, with results in a CSV or
JSON file and, if asked, the activation maps and boxes saved as images:

```bash
python -m src.cli chest    scans/          --out chest.csv --overlays chest_maps/
python -m src.cli fracture hand1.png hand2.png --out fracture.json
python -m src.cli jersey   match_photos/   --threshold 0.35 --overlays boxes/
python -m src.cli leaf     field_photos/   --out leaf.csv
```

Each row holds the image path and the model's answer: the calibrated probability of all 14 findings and the top
three for the chest X-ray, the verdict ("fracture", "none" or "refer"), probability and boxes for the fracture check,
the boxes above the threshold for jersey numbers, and the confidence level, crop and top classes for leaf disease.
The X-ray colour check is reported for every X-ray row. An unreadable image is listed with its error and the batch
goes on. After `pip install .` the same tool is available as `smartvision`.

## Docker

```bash
docker build -t smartvision .
docker run -p 8501:8501 -v smartvision-models:/cache smartvision   # then open http://localhost:8501
```

## Code

| File | Role |
|---|---|
| `src/models.py` | Pinned download and cache, preprocessing, calibration and decoding for the four models and the fracture detector |
| `src/models.lock.json` | The Hugging Face commit and SHA-256 of every model file |
| `app.py` | Streamlit dashboard |
| `src/cli.py` | Batch command-line tool (CSV or JSON results, overlay images) |
| `tests/test_models.py` | Preprocessing, calibration, the fracture and leaf decision rules, the jersey decoder, EXIF orientation, the X-ray colour check and the SHA-256 check, against stand-in sessions with the released models' input and output names |
| `tests/test_cli.py` | The command-line tool on folders and files: CSV and JSON output, overlays, the colour check and a broken image in a batch |
| `tests/test_golden.py` | The real pinned models on fixed synthetic images must reproduce the recorded outputs (`tests/golden/expected.json`) |
| `tools/pin_models.py`, `tools/make_golden.py` | Write the lock file and the golden outputs after a model is re-released |

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Reproducibility

- **Pinned models.** Every model file is fixed to one Hugging Face commit and its SHA-256 in `src/models.lock.json`.
  A file that does not match is refused, so a re-released or damaged model can never change the results silently.
- **Golden outputs.** The `golden` CI job downloads the pinned models, runs them on fixed synthetic images and checks
  the probabilities (to 1e-4) and boxes (to half a pixel) against `tests/golden/expected.json`. A change in the code,
  a library version or the platform that moves any output fails the build.
- **Same steps as the demos.** The preprocessing reproduces each project's browser demo (Pillow bilinear resizing,
  the same letterboxing and padding, the same normalisation, EXIF orientation applied).

After a model is re-released: `python3 tools/pin_models.py`, then `python3 tools/make_golden.py`, then commit both
files.

## Limitations

- Each model is only as good as its project's evaluation. The accuracy, calibration and failure cases are reported
  in the linked repositories, not re-measured here.
- The X-ray models were trained on public research datasets (NIH ChestX-ray14, FracAtlas). Images from other
  hospitals, scanners or patient groups can shift their calibration, and the "unsure: refer" rules were set on those
  datasets' validation images.
- The jersey and leaf models were trained on small public datasets (hundreds to a few thousand images). Expect
  misses on unusual camera angles, lighting or crops.
- The colour check only catches images that are clearly not X-rays (photos, screenshots); a greyscale image of
  something else, or an X-ray of another body part, still gets an answer.
- Everything runs on the CPU. The dashboard takes one image at a time and the command-line tool works through a folder
  image by image; both are research and review tools, not clinical systems.

## How to cite

```bibtex
@software{hussain2026smartvision,
  author  = {Hussain, Muzammal},
  title   = {{SmartVision: a local dashboard for four trained image models (chest X-ray findings, fracture check, jersey numbers, leaf disease)}},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/MHKhan50/SmartVision-AI-DeepLearning}
}
```

## Licence

MIT for this code. Each model keeps the licence and dataset terms of its own project.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
