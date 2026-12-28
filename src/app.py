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
MODELS = {
    "MobileNetV2 (transfer learning)": "mobilenetv2_flower.keras",
    "CNN (baseline)": "cnn_flower.keras",
}
INFO = {
    "daisy": "Bunga kecil dengan kelopak putih tipis mengelilingi pusat kuning.",
    "dandelion": "Bunga kuning bulat yang kemudian berubah menjadi bola biji putih.",
    "rose": "Kelopak berlapis-lapis yang melingkar, umumnya merah, merah muda, atau putih.",
    "sunflower": "Kepala bunga besar dengan kelopak kuning dan pusat cokelat gelap.",
    "tulip": "Bentuk seperti cangkir dengan kelopak halus dan warna beragam.",
}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Newsreader:wght@500;600&display=swap');
h2, h3 { font-family: 'Newsreader', Georgia, serif; font-weight: 600; color: #12343B; }
.block-container { padding-top: 3.5rem; max-width: 1100px; }
button[role="tab"] { font-size: 1rem; }
[data-testid="stImage"] img { border-radius: 10px; }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #D5E0E6; border-radius: 10px; padding: 14px 16px; }
.hero { background: #12343B; border-bottom: 4px solid #C2255C; border-radius: 14px; padding: 28px 32px; margin-bottom: 1.4rem; }
.hero .title { font-family: 'Newsreader', Georgia, serif; font-size: 2.4rem; font-weight: 600; color: #FFFFFF; margin: 0 0 6px; }
.hero p { color: #B9CED3; margin: 0 0 14px; max-width: 640px; }
.chips span { display: inline-block; background: #1C4A54; color: #E6F0F2; border-radius: 999px; padding: 4px 12px; margin-right: 8px; font-size: 0.85rem; }
.card { background: #FFFFFF; border: 1px solid #D5E0E6; border-radius: 12px; padding: 18px 20px; margin-bottom: 14px; }
.tag { font-size: 0.75rem; letter-spacing: 0.06em; text-transform: uppercase; color: #5B7480; }
.pred { font-family: 'Newsreader', Georgia, serif; font-size: 2.2rem; font-weight: 600; color: #12343B; line-height: 1.1; margin: 4px 0; }
.pred.unsure { color: #C2255C; }
.conf { color: #5B7480; font-size: 0.95rem; margin-bottom: 10px; }
.desc { color: #26414A; margin: 12px 0 0; font-size: 0.95rem; }
.row { display: flex; align-items: center; gap: 10px; margin: 6px 0; }
.lbl { width: 92px; font-size: 0.9rem; color: #26414A; }
.track { flex: 1; height: 10px; background: #E3EBF0; border-radius: 99px; overflow: hidden; }
.bar { height: 100%; background: #9DB4BC; border-radius: 99px; }
.bar.top { background: #C2255C; }
.val { width: 52px; text-align: right; font-size: 0.85rem; color: #26414A; }
.empty { border: 1.5px dashed #B9CBD2; border-radius: 12px; padding: 36px 20px; text-align: center; color: #5B7480; }
"""

st.set_page_config(page_title="Klasifikasi Citra Bunga", layout="wide")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)


def html(s):
    st.markdown("".join(line.strip() for line in s.splitlines()), unsafe_allow_html=True)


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


def bars(probs):
    top = int(probs.argmax())
    rows = []
    for i in np.argsort(probs)[::-1]:
        cls = "bar top" if i == top else "bar"
        rows.append(
            f'<div class="row"><span class="lbl">{names[i]}</span>'
            f'<div class="track"><div class="{cls}" style="width:{probs[i] * 100:.1f}%"></div></div>'
            f'<span class="val">{probs[i]:.1%}</span></div>'
        )
    return "".join(rows)


def result_card(label, probs, thresh):
    top = int(probs.argmax())
    if probs[top] >= thresh:
        head = f'<div class="pred">{names[top].capitalize()}</div><div class="conf">Keyakinan {probs[top]:.1%}</div>'
        note = f'<p class="desc">{INFO.get(names[top], "")}</p>'
    else:
        head = (
            f'<div class="pred unsure">Belum yakin</div>'
            f'<div class="conf">Probabilitas tertinggi {probs[top]:.1%} ({names[top]}), di bawah ambang {thresh:.0%}</div>'
        )
        note = '<p class="desc">Gambar mungkin bukan salah satu dari lima kelas bunga yang dikenali.</p>'
    html(f'<div class="card"><div class="tag">{label}</div>{head}{bars(probs)}{note}</div>')


names, metrics = load_meta()
best = metrics["Accuracy"].max()

with st.sidebar:
    st.header("Pengaturan")
    compare = st.toggle("Bandingkan kedua model", value=False)
    model_name = st.selectbox("Model", list(MODELS), disabled=compare)
    thresh = st.slider("Ambang keyakinan", 0.3, 0.95, 0.6, 0.05)
    st.caption("Di bawah ambang ini, hasil ditandai belum yakin.")

html(
    f"""
    <div class="hero">
    <div class="title">Klasifikasi Citra Bunga</div>
    <p>CNN dan MobileNetV2 dibandingkan pada dataset Flowers Recognition untuk mengenali daisy, dandelion, rose, sunflower, dan tulip.</p>
    <div class="chips"><span>5 kelas</span><span>4.317 citra</span><span>Akurasi terbaik {best:.1%}</span></div>
    </div>
    """
)

tab1, tab2, tab3 = st.tabs(["Prediksi", "Perbandingan Model", "Data dan Metode"])

with tab1:
    left, right = st.columns([1, 1.25], gap="large")
    img = None
    with left:
        sumber = st.radio("Sumber gambar", ["Unggah gambar", "Gambar contoh"], horizontal=True)
        if sumber == "Unggah gambar":
            up = st.file_uploader("Pilih foto bunga", type=["jpg", "jpeg", "png"])
            if up:
                img = Image.open(up)
        else:
            samples = sorted(p.name for p in (ART / "samples").glob("*"))
            pilih = st.selectbox("Gambar contoh", samples)
            img = Image.open(ART / "samples" / pilih)
        if img is not None:
            st.image(img)
    with right:
        if img is None:
            html('<div class="empty">Unggah foto bunga atau pilih gambar contoh untuk melihat prediksi.</div>')
        elif compare:
            for label, fname in MODELS.items():
                result_card(label, predict(load_model(fname), img), thresh)
        else:
            result_card(model_name, predict(load_model(MODELS[model_name]), img), thresh)

with tab2:
    acc, f1 = metrics["Accuracy"], metrics["F1-score"]
    c = st.columns(4)
    c[0].metric("Akurasi MobileNetV2", f"{acc['MobileNetV2']:.1%}")
    c[1].metric("Akurasi CNN", f"{acc['CNN']:.1%}")
    c[2].metric("F1 MobileNetV2", f"{f1['MobileNetV2']:.3f}")
    c[3].metric("F1 CNN", f"{f1['CNN']:.3f}")
    t_a, t_b, t_c = st.tabs(["Metrik", "Kurva training", "Confusion matrix"])
    with t_a:
        st.dataframe(metrics.round(4))
        st.image(str(ART / "perbandingan.png"))
    with t_b:
        st.caption("Selisih antara kurva train dan validasi menunjukkan tingkat overfitting.")
        k1, k2 = st.columns(2)
        k1.image(str(ART / "kurva_cnn.png"), caption="CNN (baseline)")
        k2.image(str(ART / "kurva_mobilenet.png"), caption="MobileNetV2")
    with t_c:
        st.caption("Baris adalah kelas sebenarnya, kolom adalah prediksi model. Angka di diagonal adalah prediksi yang benar.")
        m1, m2 = st.columns(2)
        m1.image(str(ART / "cm_cnn.png"), caption="CNN (baseline)")
        m2.image(str(ART / "cm_mobilenet.png"), caption="MobileNetV2")

with tab3:
    d1, d2, d3 = st.columns(3)
    with d1.container(border=True):
        st.markdown("**Data**")
        st.markdown(
            "Flowers Recognition dari Kaggle (alxmamaev), 4.317 citra dalam 5 kelas.\n\n"
            "Pembagian 80% train, 10% validasi, 10% test. Augmentasi hanya pada data train dengan rasio 1:1."
        )
    with d2.container(border=True):
        st.markdown("**Model**")
        st.markdown(
            "CNN buatan sendiri sebagai baseline.\n\n"
            "MobileNetV2 dengan transfer learning: feature extraction, lalu fine-tuning 30 layer terakhir."
        )
    with d3.container(border=True):
        st.markdown("**Pelatihan**")
        st.markdown(
            "Adam, categorical cross-entropy, batch 32.\n\n"
            "EarlyStopping dan ReduceLROnPlateau memantau val loss."
        )
    st.caption("Keterbatasan: model hanya mengenal lima kelas, sehingga gambar non-bunga tetap diarahkan ke salah satunya.")

st.caption("Proyek ujian akhir Praktikum Machine Learning")