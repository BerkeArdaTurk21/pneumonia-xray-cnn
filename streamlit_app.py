import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras

IMG_SIZE = 128
st.set_page_config(page_title="Pneumonia X-ray Classifier")
st.title("Pneumonia Classification from Chest X-rays")
st.write("Customized CNN trained on a small chest X-ray dataset (Normal vs Pneumonia).")


@st.cache_resource
def load_model():
    return keras.models.load_model("pneumonia_cnn.keras")


tab_classify, tab_results, tab_data = st.tabs(["Classify", "Results", "Dataset"])

with tab_classify:
    st.write("Upload a JPG, JPEG or PNG chest X-ray.")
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

with tab_results:
    st.subheader("Test-set results")
    st.write("58 images from patients not seen in training; positive class = Pneumonia, threshold 0.5.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", "87.9%")
    c2.metric("Recall", "87.5%")
    c3.metric("Specificity", "88.2%")
    c4.metric("F1-score", "0.857")
    st.table(pd.DataFrame({"Value": [
        "TP = 21, TN = 30, FP = 4, FN = 3", "0.879 (51 / 58)", "0.840", "0.875 (21 of 24)", "0.882 (30 of 34)",
        "0.857", "0.334", "16.4 s, 12 epochs (Tesla T4)", "49.1 MB", "98.8 ms per image (Tesla T4)"]},
        index=["Confusion matrix", "Accuracy", "Precision", "Recall / Sensitivity", "Specificity", "F1-score",
               "Test loss", "Training time", "Model size", "Inference time"]))
    st.image("results/training_curves.png", caption="Training vs validation loss and accuracy")
    st.image("results/confusion_matrix.png", caption="Confusion matrix (test set)", width=420)

with tab_data:
    st.subheader("Dataset")
    st.write("Kaggle chest X-ray pneumonia dataset (Kermany et al., 2018). Balanced subset of 400 images, "
             "split by patient so no patient appears in more than one split. Grayscale, 128x128.")
    st.table(pd.DataFrame({"Train": [140, 143, 283], "Validation": [26, 33, 59], "Test": [34, 24, 58]},
                          index=["Normal", "Pneumonia", "Total"]))
    st.image("results/example_xrays.png", caption="Example X-rays from the source dataset")
    st.image("results/dataset_samples.png", caption="Saved dataset: examples from each split")

st.caption("Disclaimer: for academic and research use only. This application is not a medical diagnostic tool.")
