"""Image classifier — Teachable Machine model on Streamlit Community Cloud.

Week 13 of AI and Cloud Applications. This is the file Streamlit Cloud runs.
Everything it needs sits next to it in the repository: model.savedmodel/, labels.txt,
requirements.txt.
"""
import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

MODEL_DIR = "model.savedmodel/"      # exactly as Teachable Machine exports it
LABELS_PATH = "labels.txt"

st.set_page_config(page_title="Image Classifier", page_icon="🔎", layout="centered")


# --------------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading the model…")
def load_model():
    """Loaded once per server. Without the cache this runs on every interaction."""
    #if not os.path.isdir(MODEL_DIR):
        #return None
    model = tf.saved_model.load(MODEL_DIR)
    infer = model.signatures["serving_default"]
    in_name = list(infer.structured_input_signature[1].keys())[0]
    out_name = list(infer.structured_outputs.keys())[0]
    labels = {}
    with open(LABELS_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                idx, name = line.split(" ", 1)   # split ONCE: "0 Ankle boot" must survive
                labels[int(idx)] = name
    return infer, in_name, out_name, labels


loaded = load_model()
if loaded is None:
    st.error(
        f"Could not find the folder `{MODEL_DIR}/` next to `app.py`.\n\n"
        "Teachable Machine exports it inside `converted_savedmodel.zip`. Unzip it and commit "
        "the whole folder — `saved_model.pb` **and** `variables/` — keeping the name exactly "
        "as exported.",
        icon="🚫",
    )
    st.stop()

infer, in_name, out_name, labels = loaded


def preprocess(img: Image.Image) -> np.ndarray:
    """Teachable Machine's own recipe: centre-crop to 224x224, scale to [-1, 1]."""
    img = ImageOps.fit(img.convert("RGB"), (224, 224), Image.Resampling.LANCZOS)
    return np.expand_dims((np.asarray(img).astype(np.float32) / 127.5) - 1.0, 0)


def classify(img: Image.Image) -> dict:
    probs = infer(**{in_name: tf.convert_to_tensor(preprocess(img))})[out_name].numpy()[0]
    return {labels[i]: float(p) for i, p in enumerate(probs)}


# --------------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
threshold = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.70, 0.05,
                              help="Below this the app answers “Not sure” rather than guessing.")
st.sidebar.caption("**Classes:** " + ", ".join(labels.values()))
st.sidebar.caption("Trained in Teachable Machine · deployed from GitHub on Streamlit Cloud.")

st.title("🔎 Image Classifier")
st.write("Upload a photo or use your camera. Nothing you send is stored.")

# --------------------------------------------------------------------- input
tab_up, tab_cam, tab_sample = st.tabs(["📁 Upload", "📸 Camera", "🖼️ Sample"])
with tab_up:
    uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
with tab_cam:
    shot = st.camera_input("Take a photo")
with tab_sample:
    samples = sorted(os.listdir("sample_images")) if os.path.isdir("sample_images") else []
    pick = st.selectbox("A bundled sample", ["—"] + samples)

source, source_name = None, None
if uploaded is not None:
    source, source_name = uploaded, uploaded.name
elif shot is not None:
    source, source_name = shot, "camera"
elif samples and pick != "—":
    source, source_name = os.path.join("sample_images", pick), pick

if "history" not in st.session_state:
    st.session_state.history = []

if source is None:
    st.info("Pick an image in one of the tabs above.", icon="👆")
    st.stop()

try:
    image = Image.open(source).convert("RGB")
except Exception as exc:
    st.error(f"That file could not be read as an image ({type(exc).__name__}). "
             "Try a JPG or a PNG.", icon="⚠️")
    st.stop()

# --------------------------------------------------------------------- output
with st.spinner("Classifying…"):
    probs = classify(image)

top = max(probs, key=probs.get)
conf = probs[top]
verdict = top if conf >= threshold else "Not sure"

left, right = st.columns(2)
with left:
    st.image(image, caption=source_name, width="stretch")
with right:
    st.metric("Prediction", verdict, delta=f"{conf * 100:.1f}% confident", delta_color="off")
    if verdict == "Not sure":
        st.warning(f"Top class **{top}** is below the {threshold:.0%} threshold.", icon="⚠️")
    else:
        st.success(f"Above the {threshold:.0%} threshold.", icon="✅")
    st.bar_chart(pd.DataFrame({"probability": probs}))

st.session_state.history.insert(0, {
    "time": datetime.now().strftime("%H:%M:%S"),
    "image": source_name,
    "prediction": verdict,
    "confidence": round(conf, 3),
})
st.subheader("This session")
st.dataframe(pd.DataFrame(st.session_state.history[:10]), width="stretch", hide_index=True)

st.caption(
    "This model was trained on a small set of photographs and is a classroom demonstration. "
    "It has no “none of these” class, so anything you show it is forced into one of "
    f"{len(labels)} answers."
)
