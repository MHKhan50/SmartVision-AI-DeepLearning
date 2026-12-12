import pandas as pd
import streamlit as st
from PIL import Image

from src import models
from src.history import add_record, clear_history, load_history
from src.vision import analyse_image

st.set_page_config(page_title="SmartVision", page_icon="👁️", layout="wide")
st.title("SmartVision")
st.caption("Four trained image models in one local dashboard: chest X-ray findings, bone fracture check, jersey numbers, leaf disease")
st.info("Research use only. The X-ray models are not medical devices and give no diagnosis. Images stay on this "
        "computer; only the model weights are downloaded, once.")

PAGES = ["Chest X-ray: 14 findings", "Fracture check", "Jersey numbers", "Leaf disease", "Image quality", "History", "About"]
page = st.sidebar.radio("Model", PAGES)


@st.cache_resource(show_spinner="Downloading the model (first time only)…")
def load(name):
    return models.session(name)


@st.cache_resource(show_spinner=False)
def fracture_cfg():
    return models.fracture_config()


@st.cache_resource(show_spinner=False)
def leaf_meta():
    return models.leaf_meta()


def upload(label="Choose a JPG or PNG image"):
    f = st.file_uploader(label, type=["jpg", "jpeg", "png"])
    return (Image.open(f), f.name) if f else (None, None)


if page == PAGES[0]:
    st.subheader("Chest X-ray: 14 findings (DenseNet121, NIH ChestX-ray14)")
    st.write("Upload a frontal chest X-ray. Each probability is calibrated on the NIH validation split and shown next to "
             "how common that finding is in the NIH test set. The heat map shows where the network looked.")
    img, name = upload()
    if img:
        r = models.cxr_predict(load("chest_xray"), img)
        left, right = st.columns([3, 2])
        with left:
            df = pd.DataFrame(r["rows"])
            st.dataframe(df.style.format({"probability": "{:.1%}", "nih_prevalence": "{:.1%}", "times_prevalence": "{:.1f}×"}),
                         use_container_width=True, hide_index=True)
        with right:
            k = st.selectbox("Heat map for", [row["finding"] for row in r["rows"]])
            st.image(models.cam_overlay(img, r["cams"][models.CXR_LABELS.index(k)]), use_container_width=True)
        st.caption("A probability several times the prevalence means the image looks more like the training images with "
                   "that label, not that the finding is present.")

elif page == PAGES[1]:
    st.subheader("Fracture check (ConvNeXt-Tiny, FracAtlas)")
    st.write("Upload a hand, leg, hip or shoulder X-ray. The model answers only when it is confident; otherwise it says "
             "it would refer the image.")
    img, name = upload()
    if img:
        cfg = fracture_cfg()
        v = models.fracture_predict(load("fracture"), img, cfg)
        a, b = st.columns([2, 3])
        a.image(img, use_container_width=True)
        title = {"fracture": "Fracture likely", "none": "No fracture found", "refer": "Unsure: refer"}[v["kind"]]
        (b.error if v["kind"] == "fracture" else b.warning if v["kind"] == "refer" else b.success)(title)
        b.metric("Calibrated probability of fracture", f"{v['probability']:.1%}")
        b.write(f"Decision threshold (chosen on validation images): {v['threshold']:.2f}. The model refers any image "
                f"where its confidence is below {v['refer_below']:.2f}; here it is {v['confidence']:.2f}.")

elif page == PAGES[2]:
    st.subheader("Jersey numbers (JerseyNet, trained from scratch)")
    st.write("Upload a match photo. JerseyNet draws a box around each jersey number it finds.")
    img, name = upload()
    if img:
        dets = models.jersey_predict(load("jersey"), img)
        thr = st.slider("Confidence threshold", 0.05, 0.9, models.JERSEY_DEFAULT_THRESHOLD, 0.01,
                        help="0.35 gave the best balance of hits and false alarms on the validation images.")
        shown = [d for d in dets if d["score"] >= thr]
        st.image(models.draw_boxes(img, dets, thr), use_container_width=True)
        st.write(f"{len(shown)} number(s) found above {thr:.2f}.")
        if shown:
            st.dataframe(pd.DataFrame(shown).round(3), use_container_width=True, hide_index=True)

elif page == PAGES[3]:
    st.subheader("Leaf disease (EfficientNet-B0 x 3 seeds, PlantDoc)")
    st.write("Upload a field photo of a leaf. The model names the crop and the disease only when it is confident enough; "
             "otherwise it says to ask an agronomist.")
    img, name = upload()
    if img:
        r = models.leaf_predict(load("leaf"), img, leaf_meta())
        a, b = st.columns([2, 3])
        a.image(img, use_container_width=True)
        {"confident": b.success, "probably": b.warning, "unsure": b.info}[r["level"]](r["headline"])
        b.write(r["note"])
        c1, c2 = b.columns(2)
        c1.metric("Likely crop", r["crop"].capitalize(), f"{r['crop_probability']:.0%}", delta_color="off")
        hp = r["healthy_probability"]
        c2.metric("Healthy or diseased", "Healthy" if hp >= 0.5 else "Diseased", f"{max(hp, 1 - hp):.0%}", delta_color="off")
        b.dataframe(pd.DataFrame(r["top"]).style.format({"probability": "{:.1%}"}), use_container_width=True, hide_index=True)

elif page == PAGES[4]:
    st.subheader("Image quality")
    img, name = upload()
    if img:
        img = img.convert("RGB")
        st.image(img, caption="Uploaded image", use_container_width=True)
        result = analyse_image(img)
        a, b, c = st.columns(3)
        a.metric("Width", f'{result["width"]} px'); b.metric("Height", f'{result["height"]} px')
        c.metric("Brightness", f'{result["brightness"]:.3f}')
        st.json(result)
        add_record(name, result["width"], result["height"], result["brightness"], result["contrast"])

elif page == PAGES[5]:
    st.subheader("Recent image-quality checks")
    records = load_history()
    if records:
        st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
        if st.button("Clear history"):
            clear_history(); st.rerun()
    else:
        st.write("Nothing saved yet.")

else:
    st.subheader("About")
    st.markdown("""
Each page runs one released model from its own research project, with that project's preprocessing and calibration:

| Page | Model | Project |
|---|---|---|
| Chest X-ray | DenseNet121, NIH ChestX-ray14, Platt-calibrated, class activation maps | [lung-disease-classification](https://github.com/MHKhan50/lung-disease-classification) |
| Fracture check | ConvNeXt-Tiny, FracAtlas, temperature-scaled, refers when unsure | [fracatlas-fracture-benchmark](https://github.com/MHKhan50/fracatlas-fracture-benchmark) |
| Jersey numbers | JerseyNet centre-point detector, trained from scratch | [jersey-number-detection](https://github.com/MHKhan50/jersey-number-detection) |
| Leaf disease | EfficientNet-B0, three seeds averaged, PlantDoc, confidence levels for advice | [smart-farming-advisory-agents](https://github.com/MHKhan50/smart-farming-advisory-agents) |

Results, test sets and limits are in each project's README and paper.
""")
