import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

ART = Path(__file__).resolve().parent.parent / "artifacts"
IMG = (224, 224)
ACCENT = "#C2255C"
MODELS = {
    "MobileNetV2 (transfer learning)": "mobilenetv2_flower.keras",
    "CNN (baseline)": "cnn_flower.keras",
}

st.set_page_config(page_title="Klasifikasi Citra Bunga", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:wght@500;600&display=swap');
h1, h2, h3 { font-family: 'Newsreader', Georgia, serif; font-weight: 600; letter-spacing: -0.01em; color: #12343B; }
h1 { font-size: 2.5rem; border-left: 6px solid #C2255C; padding-left: 14px; }
.block-container { padding-top: 2.5rem; max-width: 1100px; }
button[role="tab"] { font-size: 1rem; }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #D5E0E6; border-radius: 10px; padding: 14px 16px; }
[data-testid="stImage"] img { border-radius: 8px; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(filename):
    return keras.models.load_model(
        ART / filename,
        custom_objects={"preprocess_input": preprocess_input},
        compile=False,
        safe_mode=False,
    )


@st.cache_data
def load_meta():
    names = json.loads((ART / "class_names.json").read_text())
    metrics = pd.read_csv(ART / "metrics.csv", index_col="Model")
    return names, metrics


def predict(model, img):
    img = img.convert("RGB").resize(IMG)
    arr = np.expand_dims(np.array(img, dtype="float32"), 0)
    return model.predict(arr, verbose=0)[0]


names, metrics = load_meta()

with st.sidebar:
    st.header("Pengaturan")
    model_name = st.selectbox("Model", list(MODELS))
    thresh = st.slider("Ambang keyakinan", 0.3, 0.95, 0.6, 0.05)
    st.caption("Di bawah ambang ini, hasil ditandai tidak yakin.")

st.title("Klasifikasi Citra Bunga")
st.caption("CNN dan MobileNetV2 pada dataset Flowers Recognition. Lima kelas: daisy, dandelion, rose, sunflower, tulip.")

tab1, tab2, tab3 = st.tabs(["Prediksi", "Perbandingan Model", "Data dan Metode"])

with tab1:
    sumber = st.radio("Sumber gambar", ["Unggah gambar", "Gambar contoh"], horizontal=True)
    img = None
    if sumber == "Unggah gambar":
        up = st.file_uploader("Pilih foto bunga", type=["jpg", "jpeg", "png"])
        if up:
            img = Image.open(up)
    else:
        samples = sorted(p.name for p in (ART / "samples").glob("*"))
        pilih = st.selectbox("Gambar contoh", samples)
        img = Image.open(ART / "samples" / pilih)

    if img is not None:
        model = load_model(MODELS[model_name])
        probs = predict(model, img)
        top = int(probs.argmax())
        col1, col2 = st.columns([1, 1.2])
        with col1:
            st.image(img)
        with col2:
            if probs[top] >= thresh:
                st.subheader(names[top].capitalize())
                st.caption(f"Keyakinan {probs[top]:.1%}")
            else:
                st.warning(f"Keyakinan model rendah ({probs[top]:.1%}). Gambar mungkin bukan bunga dari lima kelas ini.")
            st.bar_chart(pd.DataFrame({"Probabilitas": probs}, index=names), color=GREEN)

with tab2:
    acc = metrics["Accuracy"]
    a, b, c = st.columns(3)
    a.metric("Akurasi MobileNetV2", f"{acc['MobileNetV2']:.1%}")
    b.metric("Akurasi CNN", f"{acc['CNN']:.1%}")
    c.metric("Selisih", f"{(acc['MobileNetV2'] - acc['CNN']) * 100:.1f} poin")
    st.dataframe(metrics.round(4))
    st.image(str(ART / "perbandingan.png"))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**CNN (baseline)**")
        st.image(str(ART / "kurva_cnn.png"))
        st.image(str(ART / "cm_cnn.png"))
    with c2:
        st.markdown("**MobileNetV2**")
        st.image(str(ART / "kurva_mobilenet.png"))
        st.image(str(ART / "cm_mobilenet.png"))

with tab3:
    st.markdown(
        """
**Dataset.** Flowers Recognition dari Kaggle (alxmamaev), 5 kelas.

**Pembagian data.** 80% train, 10% validasi, 10% test. Augmentasi hanya pada data train, rasio 1:1.

**Model.** CNN buatan sendiri sebagai baseline, dan MobileNetV2 dengan transfer learning (feature extraction, lalu fine-tuning 30 layer terakhir).
"""
    )