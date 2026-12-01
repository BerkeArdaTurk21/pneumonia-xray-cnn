# Pneumonia Classification from Chest X-rays (Customized CNN)

Deep Learning Lab 7 — Vizja University, 01.12.2026 · Berke Turk

**Colab notebook:** https://colab.research.google.com/drive/1eIRJwiH2dFZAXiGB_3XMzUpx--avDuMW?usp=sharing
**Live app:** https://berke-turk-pneumonia-xray-cnn.streamlit.app/ — test images that were not used in training are in
`dataset.zip` → `dataset/test/`.

A customized CNN (3 convolution blocks, no pre-trained weights) that classifies chest X-ray images as **Normal** or **Pneumonia**, trained on a balanced 400-image subset with a patient-level 70/15/15 split, plus a Streamlit web app with image upload.

## Files
| File | What it is |
|---|---|
| `Lab7_Pneumonia_CNN_v2.ipynb` | Full Colab notebook: data, split, preprocessing, CNN, training, evaluation, Gradio demo |
| `dataset.zip` | The exact 400 images used (128×128 grayscale PNG, `train/val/test/Normal|Pneumonia`) + `manifest.csv` |
| `pneumonia_cnn.keras` | Trained model |
| `streamlit_app.py`, `requirements.txt` | Web app for Streamlit Community Cloud |

## Results (test set: 58 images from unseen patients; positive class = Pneumonia)
| Metric | Value |
|---|---|
| Confusion matrix | TP = 21, TN = 30, FP = 4, FN = 3 |
| Accuracy | 0.879 (51 / 58) |
| Recall / Sensitivity | 0.875 (21 of 24 pneumonia cases found) |
| Specificity | 0.882 (30 of 34 normal X-rays recognised) |
| F1-score | 0.857 |
| Training time | 16.4 s, 12 epochs, Tesla T4 (early stopping) |
| Model size | 49.1 MB |

Inference time, training curves and the full classification report are in sections 8–12 of the notebook.

**Design note:** a first version with BatchNormalization after every convolution predicted "Pneumonia" for every test image
(only 18 training steps per epoch, so the BatchNorm statistics used at inference did not settle); removing it fixed the problem.

## Deployment
Hugging Face now requires a paid plan for Gradio and Docker Spaces, so the app is deployed for free on Streamlit Community Cloud
from this repository (main file `streamlit_app.py`, Python 3.12).

## Run the app locally
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Data
Kermany et al., Cell 2018 — Kaggle: paultimothymooney/chest-xray-pneumonia.

**Disclaimer:** for academic and research use only; not a medical diagnostic tool.
