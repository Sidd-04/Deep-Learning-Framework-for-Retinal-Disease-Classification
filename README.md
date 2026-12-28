# Explainable Retinal Disease Classification using CBAM-Enhanced EfficientNetB0

A 4-class retinal image classifier that detects **Normal**, **Cataract**,
**Diabetic Retinopathy**, and **Glaucoma** from eye fundus/lens images —
built as a single end-to-end deep learning model with built-in visual
explainability.

---

## 1. Problem this project solves

Screening for eye diseases like cataract, diabetic retinopathy (DR), and
glaucoma requires a trained ophthalmologist and specialized equipment —
slow to scale, especially in low-resource settings where routine
screening is limited or unavailable. DR and glaucoma are often
**asymptomatic in early stages**; by the time symptoms appear, damage can
already be irreversible. An automated, fast, image-based first-pass
screening tool can flag likely disease early, prioritizing who needs a
specialist urgently instead of waiting for a manual review queue.

**Dataset:** [Eye Diseases Classification](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification)
by gunavenkatdoddi (Kaggle) — 4 balanced classes, ~1000 images/class.

---

## 2. Limitations of existing / typical approaches

| Typical approach | Limitation |
|---|---|
| Plain CNN on raw images, no preprocessing | Fundus images often have low local contrast — vessels, lesions, and the optic disc are hard to distinguish clearly, wasting model capacity on compensating for poor image quality |
| CNN with only global average pooling | Treats every pixel and every feature channel equally — no mechanism to focus on the specific region that matters for a given disease (e.g. the optic disc for glaucoma, scattered lesion sites for DR) |
| Softmax-only classification, no explanation | Gives a prediction with zero visual justification — a black box, which is hard to trust in any medical context |
| Reporting accuracy only | Hides which specific class is failing and why — in a screening tool, missing a real disease case (a false negative) is far more costly than a false alarm, and overall accuracy doesn't show that |

## What this project does differently

- **CLAHE contrast enhancement** before anything else, so the network
  sees sharper vessel, lesion, and optic-disc detail instead of a flat,
  low-contrast image.
- **CBAM attention** (channel + spatial) forces the network to weight
  *which feature channels* and *which spatial regions* matter most,
  instead of treating the whole image and every channel equally.
- **Grad-CAM++ explainability** on every prediction, so the exact pixels
  driving a diagnosis can be visually inspected — since this is a single
  end-to-end model, the heatmap explains the actual decision-maker, not
  an auxiliary or discarded component.
- **A single, simple architecture** — deliberately not a multi-stage
  hybrid pipeline (a CNN+XGBoost variant was built and benchmarked
  separately; see Section 6 for why the simpler model was kept).
- **Per-class, clinically-aware evaluation** — recall and false negatives
  per disease, not just one overall accuracy number.

---

## 3. Architecture

```
Input image (any size, JPG/PNG)
        |
        v
CLAHE contrast enhancement   --------------------  (H, W, 3)
        |
        v
Resize + Normalize           --------------------  (224, 224, 3)
        |
        v
EfficientNetB0 conv layers   --------------------  (1280, 7, 7)
        |
        v
CBAM - Channel Attention     --------------------  (1280, 7, 7)
        |   (re-weights which of the 1280 channels matter)
        v
CBAM - Spatial Attention     --------------------  (1280, 7, 7)
        |   (re-weights which pixel regions matter)
        v
Global Average Pool          --------------------  (1280,)
        |
        v
Dropout (0.5)
        |
        v
Linear(1280 -> 4)            --------------------  (4,)
        |
        v
Softmax -> class probabilities
        |
        +--> argmax -> predicted class (Normal / Cataract / DR / Glaucoma)
        +--> Grad-CAM++ on the last EfficientNetB0 conv block -> heatmap
```

**One single model, trained end-to-end.** There is no separate
feature-extraction stage, no dimensionality reduction, and no second
classifier — the CNN that learns the features is the same model that
makes the final decision.

---

## 4. How each architecture component works

**CLAHE (Contrast Limited Adaptive Histogram Equalization)**
Standard histogram equalization can over-amplify noise in flat regions.
CLAHE divides the image into small tiles, equalizes contrast within each
tile independently, and clips the histogram to limit noise amplification.
On fundus images this makes blood vessels, hemorrhages, and the optic
disc edge noticeably more distinct before the image ever reaches the CNN.

**EfficientNetB0**
A convolutional neural network pretrained on ImageNet, then fine-tuned
here on retinal images. Its convolutional layers progressively extract
low-level features (edges, textures) in early layers and high-level,
disease-relevant patterns in later layers, ending in a 1280-channel
feature map. Chosen for its strong accuracy-per-parameter efficiency and
because transfer learning from ImageNet gives a solid head start on a
mid-sized medical dataset.

**CBAM (Convolutional Block Attention Module)**
Applied on the 1280-channel feature map, in two sequential steps:
- *Channel attention* — looks across all 1280 channels and learns to
  "turn up" the channels that respond most strongly to disease-relevant
  patterns, and suppress channels carrying less useful information.
- *Spatial attention* — looks across the spatial map (7x7 grid) and
  learns which *regions* of the image matter most for the current
  channels — e.g. the optic disc area for glaucoma-relevant features.

Both attention maps are lightweight (computed from pooled statistics of
the feature map itself) and multiply directly onto the feature map,
re-weighting it before pooling — the network isn't forced to treat every
channel and every region as equally important.

**Global Average Pooling**
Collapses the (1280, 7, 7) attention-refined feature map into a single
1280-number vector per image by averaging each channel spatially. This
is what "summarizes" the whole image into one fixed-size representation.

**Dropout (0.5) + Linear(1280 -> 4)**
Dropout randomly zeroes half the features during training to prevent the
classifier from over-relying on any specific subset of features. The
final linear layer projects the 1280-D vector down to 4 raw scores
(logits), one per class, and softmax converts these into probabilities
that sum to 1.

**Grad-CAM++**
Computes gradients of the predicted class's score with respect to the
activations in EfficientNetB0's last convolutional block, weights the
feature map channels by how much each contributed to the prediction, and
produces a heatmap showing which image regions drove the decision. Since
this model has no separate downstream classifier, Grad-CAM++ here
explains the *actual* decision-maker — not an auxiliary or discarded
component, unlike a hybrid CNN+classical-ML pipeline would.

---

## 5. Training flow

1. **Data split** — stratified train/validation/test split, preserving
   class balance across all three sets.
2. **Augmentation (train only)** — horizontal/vertical flip, brightness/
   contrast jitter, hue/saturation shift, grid distortion, coarse
   dropout, Gaussian blur. Applied fresh and randomly each epoch, only
   to the training set — the validation set stays untouched (only
   resize/normalize) so validation loss measures real generalization,
   not random image variation.
3. **Loss** — weighted cross-entropy (class weights correct for any
   imbalance) with label smoothing (0.05) to reduce overconfidence.
4. **Optimizer** — AdamW with weight decay (5e-4), a 2-epoch linear
   warmup, then cosine annealing learning-rate decay across the
   remaining epochs, and gradient clipping for stability.
5. **Early stopping** — training halts if validation loss doesn't
   improve for a set number of epochs (patience = 8), and the model
   weights are rolled back to the **best validation checkpoint**, not
   simply whatever weights existed at the final epoch.
6. **End-to-end backpropagation** — gradients flow from the softmax
   output all the way back through CBAM and every EfficientNetB0 layer.
   The network that learns the features *is* the network that classifies
   — there's no frozen intermediate stage.

---

## 6. What happens when you upload an image (inference flow)

1. **Decode** the uploaded image into a pixel array.
2. **CLAHE** — the same contrast enhancement used during training.
3. **Resize + normalize** to 224x224, using the same mean/std as
   training (must match exactly, or the network sees data that looks
   statistically different from what it learned on).
4. **Forward pass** through the trained EfficientNetB0 + CBAM model —
   one continuous computation, no separate stages.
5. **Softmax** converts the 4 output logits into probabilities.
   Highest probability = predicted class.
6. **Severity heuristic** — the confidence of the top prediction is
   mapped to a Mild/Moderate/Severe label (a confidence-based heuristic,
   not a clinically validated severity score — this dataset has no
   severity ground truth, only 4 diagnostic classes).
7. **(Optional) Grad-CAM++** — recomputes gradients through the same
   model for the predicted class, producing a heatmap overlay showing
   exactly which pixels drove that specific prediction.

---

## 7. Why this architecture (and why not a hybrid pipeline)

An earlier version of this project used a hybrid design — the same
EfficientNetB0+CBAM backbone, but with PCA dimensionality reduction and
an XGBoost classifier trained on top of the frozen CNN features, instead
of the CNN's own softmax layer. Both versions were benchmarked
side-by-side, same data, same split:

| Variant | Test Accuracy | ROC-AUC |
|---|---|---|
| EfficientNetB0 + CBAM (this version, softmax) | 92.89% | 0.9906 |
| EfficientNetB0 + CBAM + PCA + XGBoost (hybrid) | ~93.36% | 0.9914 |

The hybrid showed a small, real accuracy edge in that comparison —
concentrated specifically in better separating Normal from Glaucoma
cases. However, the hybrid pipeline was **not** kept for the final
version, for concrete reasons:
- **Grad-CAM validity** — in the hybrid, the CNN's classifier head is
  discarded after training and Grad-CAM only explains that discarded
  head, not XGBoost's actual decision. In this single-model version,
  Grad-CAM explains the real decision-maker.
- **Simplicity and fewer failure points** — one model, one saved
  artifact, one training run, instead of two disconnected training
  stages and four separate saved objects (CNN weights, scaler, PCA,
  XGBoost model) that all have to stay in sync.
- **The accuracy gap was small (~0.5 point) and not worth the added
  complexity, deployment overhead, and reduced explainability for a
  screening-tool use case.**

This is stated explicitly rather than hidden: the simpler architecture
was a deliberate trade-off, not the accidental result of not testing the
alternative.

---

## 8. Metrics (this notebook's actual result)

| Metric | Score |
|---|---|
| Test Accuracy | **92.89%** |
| Validation Accuracy | 92.44% |
| Train Accuracy | 99.00% |
| Macro ROC-AUC (OvR) | **0.9906** |
| Training time | 33.52 min |
| Inference time | 8.76 ms/image (~114 images/sec) |
| Total parameters | 4,217,570 |

**Per-class performance:**

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.90 | 0.88 | 0.89 | 215 |
| Cataract | 0.94 | 0.92 | 0.93 | 208 |
| Diabetic Retinopathy | 1.00 | 1.00 | 1.00 | 220 |
| Glaucoma | 0.87 | 0.91 | 0.89 | 201 |

**Clinical read of these numbers, not just the raw accuracy:**
- **Diabetic Retinopathy is essentially solved** (perfect precision and
  recall) — DR's scattered lesion patterns (hemorrhages, exudates) create
  strong, distinct visual signals the model reliably picks up on. This is
  the highest-stakes class if missed, and it has zero false negatives.
- **Glaucoma and Normal are the main confusion pair**, in both
  directions — consistent with the clinical reality that early-stage
  glaucoma's optic-disc changes can be visually subtle and can resemble
  a healthy fundus. This is the model's honest, most important
  limitation, and the one to prioritize if extending this work.
- **Train accuracy (99.00%) vs. test accuracy (92.89%)** shows some
  overfitting remains even after regularization (dropout 0.5, weight
  decay, augmentation) — expected on a dataset of this size (~2700
  training images) and worth further work (cross-validation, more data,
  or stronger regularization) before treating this as production-ready.

---

## 9. Libraries used and what each one does

| Library | Used for |
|---|---|
| **PyTorch** | Core deep learning framework — builds and trains the EfficientNetB0 + CBAM model, backpropagation, GPU tensor operations |
| **torchvision** | Provides the pretrained `efficientnet_b0` architecture and ImageNet weights used as the starting point for fine-tuning |
| **Albumentations** | Image preprocessing and augmentation pipeline — resize, normalize, and training-time augmentations (flips, brightness/contrast, hue/saturation, distortion, dropout, blur) |
| **OpenCV (cv2)** | Reads images from disk, converts color spaces, and implements CLAHE contrast enhancement |
| **NumPy** | Array/matrix operations — stacking predictions, computing class weights, general numerical work |
| **Pandas** | Builds and manages the image/label dataframe, train/val/test split bookkeeping |
| **scikit-learn** | Stratified train/test splitting, evaluation metrics (`classification_report`, `confusion_matrix`, `accuracy_score`, `roc_auc_score`), and `TSNE` for feature-space visualization |
| **pytorch-grad-cam** | Generates the Grad-CAM++ heatmaps that visually explain which pixels influenced the model's prediction |
| **matplotlib / seaborn** | All plotting — CLAHE before/after comparisons, ROC curves, confusion matrix heatmap, t-SNE scatter plots, Grad-CAM overlays, prediction visualizations |
| **joblib** | Saving/loading the class label mapping alongside the trained model |
| **kaggle** | Command-line tool to download the dataset directly from Kaggle |

---

## 10. Limitations

- **Severity grading is a confidence-based heuristic, not clinically
  validated.** It's derived from the model's confidence in its top
  prediction, not from any severity-labeled ground truth (this dataset
  only has 4 diagnostic classes, no severity labels). Model confidence
  is not the same as disease severity.
- **Single dataset, single train/val/test split.** No k-fold
  cross-validation and no external validation set from a different
  clinic/camera — reported metrics are one draw, not a fully stable
  estimate of real-world generalization.
- **Train/test accuracy gap (~6 points)** indicates some residual
  overfitting even after regularization — worth addressing with more
  data, cross-validation, or further tuning before any production use.
- **Normal-vs-Glaucoma is the model's weakest boundary**, consistent
  with the genuine clinical difficulty of distinguishing early-stage
  glaucoma from a healthy fundus — this is the honest priority area for
  improvement, not a data or code bug.
- **This is a screening aid, not a diagnostic tool** — intended to flag
  likely cases for specialist review, not to replace clinical diagnosis.

---

## 11. How to run

```bash
git clone https://github.com/<your-username>/retinal-disease-classification.git
cd retinal-disease-classification
pip install -r requirements.txt
```

Download the dataset from Kaggle (requires a `kaggle.json` API key):
```bash
kaggle datasets download -d gunavenkatdoddi/eye-diseases-classification
unzip eye-diseases-classification.zip -d dataset
```

Then open the notebook and run cells top to bottom.

---

## 12. RetinaAI Web Application (Streamlit + FastAPI)

An interactive web application (**RetinaAI – Retinal Disease Detection**) built with **FastAPI** (backend inference & Grad-CAM++) and **Streamlit** (frontend UI).

### Project Structure

```text
.
├── backend/
│   ├── main.py               # FastAPI app & endpoints (/, /health, /predict, /explain)
│   ├── model_loader.py       # EfficientNetB0 + CBAM architecture & checkpoint loading
│   ├── preprocessing.py      # CLAHE, resize (224x224), and ImageNet normalization
│   ├── prediction.py         # Softmax classification inference
│   └── explainability.py     # Grad-CAM++ heatmap and overlay generation
├── frontend/
│   ├── app.py                # Streamlit medical AI interface
│   └── styles.py             # Custom CSS styling
├── efficientnet_cbam_model.pth
├── label_map.pkl
├── requirements.txt
└── README.md
```

### Installation

```bash
pip install -r requirements.txt
```

### Execution

Run the FastAPI backend and Streamlit frontend as two independent services from the project root:

1. **Start the FastAPI backend:**
   ```bash
   uvicorn backend.main:app --reload
   ```
   The API will be available at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0.1:8000/docs`).

2. **Start the Streamlit frontend:**
   ```bash
   streamlit run frontend/app.py
   ```
   Optionally set `RETINAAI_BACKEND_URL` if the backend runs on a different host/port (defaults to `http://127.0.0.1:8000`).

### Disclaimer

This application is intended for educational and research purposes only. Its predictions are not a substitute for professional ophthalmological diagnosis.

---

## Tech stack

`PyTorch` - `torchvision` (EfficientNetB0) - `Albumentations` (CLAHE,
augmentation) - `OpenCV` - `scikit-learn` (metrics, t-SNE) -
`pytorch-grad-cam` (Grad-CAM++) - `matplotlib` / `seaborn` -
`FastAPI` - `Uvicorn` - `Pydantic` - `Streamlit` - `Pillow`
