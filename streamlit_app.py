import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

IMG_SIZE = 128
st.set_page_config(page_title="Pneumonia X-ray Classifier")
st.title("Pneumonia Classification from Chest X-rays")
st.write("Customized CNN trained on a small chest X-ray dataset (Normal vs Pneumonia). Upload a JPG, JPEG or PNG chest X-ray.")


@st.cache_resource
def load_model():
    return keras.models.load_model("pneumonia_cnn.keras")


if "uploader" not in st.session_state:
    st.session_state.uploader = 0
file = st.file_uploader("Chest X-ray image", type=["jpg", "jpeg", "png"], key=f"up{st.session_state.uploader}")
if file is not None:
    img = Image.open(file)
    st.image(img, caption="Uploaded image", width=300)
    col1, col2 = st.columns(2)
    if col1.button("Classify Image", type="primary"):
        x = np.asarray(img.convert("L").resize((IMG_SIZE, IMG_SIZE)), dtype="float32")[None, ..., None] / 255.0
        p = float(load_model().predict(x, verbose=0)[0, 0])
        label = "Pneumonia" if p >= 0.5 else "Normal"
        st.subheader(f"Prediction: {label}")
        st.write("Class probabilities:")
        st.progress(p, text=f"Pneumonia: {p:.1%}")
        st.progress(1 - p, text=f"Normal: {1 - p:.1%}")
    if col2.button("Clear"):
        st.session_state.uploader += 1
        st.rerun()

st.caption("Disclaimer: for academic and research use only. This application is not a medical diagnostic tool.")
