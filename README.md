# Pneumonia Classification from Chest X-rays (Customized CNN)

Deep Learning Lab 7 — Vizja University, 01.12.2026 · Berke Turk

A customized CNN (3 convolution blocks, no pre-trained weights) that classifies chest X-ray images as **Normal** or **Pneumonia**, trained on a balanced 400-image subset with a patient-level 70/15/15 split, plus a Streamlit web app with image upload.

## Files
| File | What it is |
|---|---|
| `Lab7_Pneumonia_CNN_v2.ipynb` | Full Colab notebook: data, split, preprocessing, CNN, training, evaluation, Gradio demo |
| `dataset.zip` | The exact 400 images used (128×128 grayscale PNG, `train/val/test/Normal|Pneumonia`) + `manifest.csv` |
| `pneumonia_cnn.keras` | Trained model |
| `streamlit_app.py`, `requirements.txt` | Web app for Streamlit Community Cloud |

## Results
Test-set metrics (accuracy, precision, recall, specificity, F1, confusion matrix, training time, model size, inference time) are in sections 8–12 of the notebook.

## Run the app locally
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Data
Kermany et al., Cell 2018 — Kaggle: paultimothymooney/chest-xray-pneumonia.

**Disclaimer:** for academic and research use only; not a medical diagnostic tool.
