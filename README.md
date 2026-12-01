# Pneumonia Classification from Chest X-rays (Customized CNN)

Deep Learning Lab 7 — Vizja University, 01.12.2026 · Berke Turk

**Live app:** https://berke-turk-pneumonia-xray-cnn.streamlit.app/
--
**Colab notebook:** https://colab.research.google.com/drive/1eIRJwiH2dFZAXiGB_3XMzUpx--avDuMW?usp=sharing

A customized CNN (3 convolution blocks, no pre-trained weights) that classifies chest X-ray images as **Normal** or **Pneumonia**,
trained on a balanced 400-image subset with a patient-level 70/15/15 split, deployed as a Streamlit web app with image upload.

## Repository structure
```
pneumonia-xray-cnn/
├── streamlit_app.py            # web app (Streamlit Community Cloud entry point)
├── requirements.txt            # app dependencies
├── pneumonia_cnn.keras         # trained model
├── notebooks/
│   └── Lab7_Pneumonia_CNN_v2.ipynb   # data, split, preprocessing, CNN, training, evaluation
├── data/
│   └── dataset.zip             # the exact 400 images used (128x128 PNG, train/val/test) + manifest.csv
└── results/
    ├── notebook_outputs.txt    # all text outputs of the Colab run (model summary, training log, metrics, report)
    ├── example_xrays.png       # example Normal and Pneumonia X-rays from the source dataset
    ├── training_curves.png     # training vs validation loss and accuracy
    ├── confusion_matrix.png    # test-set confusion matrix
    ├── dataset_samples.png     # example images from each split
    ├── app_normal.png          # deployed app: Normal X-ray
    ├── app_pneumonia.png       # deployed app: Pneumonia X-ray
    └── huggingface_paid_plan.png   # deployment attempt on Hugging Face (Gradio Spaces need a paid plan)
```
The app files stay in the root because Streamlit Community Cloud runs `streamlit_app.py` from there.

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
| Inference time | 98.8 ms per image (mean of 50 single-image calls, Tesla T4) |

The full training log, model summary and classification report are in [`results/notebook_outputs.txt`](results/notebook_outputs.txt).

| Training curves | Confusion matrix |
|---|---|
| ![Training curves](results/training_curves.png) | ![Confusion matrix](results/confusion_matrix.png) |

## Deployed app
| Normal X-ray | Pneumonia X-ray |
|---|---|
| ![App: Normal](results/app_normal.png) | ![App: Pneumonia](results/app_pneumonia.png) |

Test images that were not used in training are in `data/dataset.zip` → `dataset/test/`.

## Method
- **Data:** 200 Normal + 200 Pneumonia X-rays, split by patient (no patient in more than one split): 283 train / 59 validation / 58 test.

  ![Example X-rays](results/example_xrays.png)
  ![Dataset samples](results/dataset_samples.png)
- **Preprocessing:** grayscale, 128×128, pixels scaled to [0, 1]; augmentation (rotation, zoom, shift, contrast) on the training set only.
- **Model:** Conv(32) → Pool → Conv(64) → Pool → Conv(128) → Pool → Flatten → Dropout(0.5) → Dense(128, ReLU) → Dense(1, Sigmoid);
  Adam (lr 0.001), binary cross-entropy, batch size 16, EarlyStopping on validation loss.
- **Design note:** a first version with BatchNormalization after every convolution predicted "Pneumonia" for every test image
  (only 18 training steps per epoch, so the BatchNorm statistics used at inference did not settle); removing it fixed the problem.

## Deployment
Hugging Face now requires a paid plan for Gradio and Docker Spaces (`results/huggingface_paid_plan.png`), so the app is deployed for
free on Streamlit Community Cloud from this repository (main file `streamlit_app.py`, Python 3.12).

Run locally:
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Data
Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell 2018 —
Kaggle: paultimothymooney/chest-xray-pneumonia.

**Disclaimer:** for academic and research use only; not a medical diagnostic tool.
