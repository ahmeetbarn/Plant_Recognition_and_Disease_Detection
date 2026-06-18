from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from src.disease_info import get_info, load_disease_info


BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "plant_disease_model.keras"
CLASS_PATH = BASE_DIR / "models" / "class_names.json"
PLANT_MODEL_PATH = BASE_DIR / "models" / "plant_recognition_model.keras"
PLANT_CLASS_PATH = BASE_DIR / "models" / "plant_class_names.json"
INFO_PATH = BASE_DIR / "disease_info.json"
DETAIL_PATH = BASE_DIR / "treatment_details.json"
IMAGE_SIZE = 224
PLANT_CONFIDENCE_THRESHOLD = 0.60
PLANT_MARGIN_THRESHOLD = 0.20


st.set_page_config(page_title="Akilli Bitki Hastaligi Testi", layout="wide")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_plant_model():
    return tf.keras.models.load_model(PLANT_MODEL_PATH)


@st.cache_data
def load_classes():
    return json.loads(CLASS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_plant_classes():
    return json.loads(PLANT_CLASS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_treatment_details():
    if not DETAIL_PATH.exists():
        return {}
    return json.loads(DETAIL_PATH.read_text(encoding="utf-8"))


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    return np.expand_dims(np.asarray(image), axis=0)


def write_list(items: list[str]) -> None:
    for item in items:
        st.write(f"- {item}")


st.title("Akilli Bitki Hastaligi Testi")
st.caption(
    "Uygulama bitki tanima modeli hazirsa once bitki turunu, sonra hastalik/zararli sinifini ve tedavi planini gosterir."
)

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.warning("Model henuz egitilmemis. Once egitim komutlarini calistirin.")
    st.code(
        "python prepare_dataset.py --zip data/archive.zip\n"
        "python train.py --epochs 15 --fine-tune-epochs 8\n"
        "streamlit run app.py",
        language="bash",
    )
    st.stop()

model = load_model()
class_names = load_classes()
disease_info = load_disease_info(INFO_PATH)
treatment_details = load_treatment_details()
plant_model_ready = PLANT_MODEL_PATH.exists() and PLANT_CLASS_PATH.exists()
if plant_model_ready:
    plant_model = load_plant_model()
    plant_class_names = load_plant_classes()
else:
    plant_model = None
    plant_class_names = []
    st.warning("Bitki tanima modeli henuz egitilmemis. Bitki turu icin setup_plant_dataset.ps1, prepare_plant_dataset.py ve train_plant.py komutlarini calistirin.")

uploaded = st.file_uploader("Bitki hastaligi fotografi yukleyin", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded)
    left, right = st.columns([0.9, 1.1])
    with left:
        st.image(image, caption="Yuklenen gorsel", use_column_width=True)

    probs = model.predict(preprocess(image), verbose=0)[0]
    plant_probs = plant_model.predict(preprocess(image), verbose=0)[0] if plant_model_ready else None
    order = np.argsort(probs)[-5:][::-1]
    best_idx = int(order[0])
    label = class_names[best_idx]
    confidence = float(probs[best_idx])
    second_confidence = float(probs[order[1]]) if len(order) > 1 else 0.0
    info = get_info(label, disease_info)
    detail = treatment_details.get(label, {})

    with right:
        if plant_probs is not None:
            plant_order = np.argsort(plant_probs)[-5:][::-1]
            plant_best_idx = int(plant_order[0])
            plant_label = plant_class_names[plant_best_idx]
            plant_confidence = float(plant_probs[plant_best_idx])
            plant_second_confidence = float(plant_probs[plant_order[1]]) if len(plant_order) > 1 else 0.0
            plant_is_uncertain = (
                plant_confidence < PLANT_CONFIDENCE_THRESHOLD
                or plant_confidence - plant_second_confidence < PLANT_MARGIN_THRESHOLD
            )
            st.subheader("Bitki tanima sonucu")
            st.metric("Muhtemel bitki", "Guvenilir taninamadi" if plant_is_uncertain else plant_label)
            st.progress(plant_confidence)
            st.write(f"En yuksek olasilik: **{plant_label} - %{plant_confidence * 100:.1f}**")
            if plant_is_uncertain:
                st.warning(
                    "Bitki tanima guveni dusuk. Bu durumda ilk siradaki bitki adi kesin sonuc gibi kullanilmamali. "
                    "Daha yakin, arka plani sade, yaprak/bitki formunu net gosteren bir fotograf deneyin."
                )

        st.subheader("Tahmin sonucu")
        st.metric("Muhtemel sinif", label)
        st.progress(confidence)
        st.write(f"Guven orani: **%{confidence * 100:.1f}**")

        if confidence < 0.70:
            st.warning("Guven orani dusuk. Daha net, tek hastalik belirtisine odaklanan bir fotografla tekrar deneyin.")
        elif confidence - second_confidence < 0.15:
            st.warning("Ilk iki tahmin birbirine yakin. Sonucu kesin tani gibi kullanmayin.")

        st.write(f"**Durum:** {info['status']}")
        st.write(f"**Hastalik/Zararli:** {info['disease']}")
        st.info(info["summary"])

    st.subheader("Tedavi ve mucadele plani")

    if detail:
        st.write("**Belirtiyi dogrulama**")
        st.write(detail["diagnosis"])

        c1, c2 = st.columns(2)
        with c1:
            st.write("**Hemen yapilacaklar**")
            write_list(detail["immediate"])

            st.write("**Tedavi / mucadele**")
            write_list(detail["treatment"])

        with c2:
            st.write("**Tekrarini onleme**")
            write_list(detail["prevention"])

            st.write("**Dikkat**")
            st.warning(detail["warning"])
    else:
        st.write("**Yapilmasi gerekenler**")
        write_list(info["actions"])
        st.write("**Onleme onerileri**")
        write_list(info["prevention"])
        st.caption(info["note"])

    st.subheader("En olasi 5 tahmin")
    chart_data = {class_names[i]: float(probs[i]) for i in order}
    st.bar_chart(chart_data)

    if plant_probs is not None:
        st.subheader("En olasi 5 bitki tahmini")
        plant_chart_data = {plant_class_names[i]: float(plant_probs[i]) for i in plant_order}
        st.bar_chart(plant_chart_data)
else:
    st.empty()
