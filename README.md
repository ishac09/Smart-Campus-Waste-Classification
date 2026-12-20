# ♻️ Smart Campus Waste Classification

A custom convolutional neural network (CNN) that classifies a photo of a waste
item into one of **12 categories** and tells you how to dispose of it — built
to make waste segregation on a campus faster and less guessy. Training runs in
**Google Colab**; a **Streamlit** app serves the trained model.

![Project workflow](assets/workflow.svg)

## Categories

| # | Folder name (dataset) | Display name |
|---|----------------------|--------------|
| 1 | `battery` | Battery |
| 2 | `biological` | Biological / Organic |
| 3 | `brown-glass` | Brown Glass |
| 4 | `cardboard` | Cardboard |
| 5 | `clothes` | Clothes |
| 6 | `green-glass` | Green Glass |
| 7 | `metal` | Metal |
| 8 | `paper` | Paper |
| 9 | `plastic` | Plastic |
| 10 | `shoes` | Shoes |
| 11 | `trash` | General Trash |
| 12 | `white-glass` | White Glass |

## How it works

1. **Preprocessing** — every image is converted to RGB, resized to
   224×224 and scaled to pixel values in [0, 1] (`src/common.py`, shared by
   training, the CLI predictor and the app so they can never drift apart).
2. **Augmentation (training only)** — random horizontal flips, small
   rotations, zooms, translations and contrast changes, so the model does
   not memorise exact photos.
3. **Custom CNN** (`src/train.py`) — four convolutional blocks
   (32 → 64 → 128 → 256 filters; each block: two 3×3 convolutions with
   batch normalisation and ReLU, max-pooling, dropout), then global average
   pooling, a 256-unit dense layer with dropout, and a 12-way softmax.
4. **Class weights** — inverse-frequency weights counter the dataset's class
   imbalance (e.g. far more `clothes` images than `brown-glass`).
5. **Callbacks** — early stopping, best-checkpoint saving (by validation
   loss) and learning-rate reduction on plateau.
6. **App** — upload or photograph an item; the app shows the top-3 predicted
   categories with confidences and a disposal recommendation. An Analytics
   page displays the real test metrics saved during training.

## Project structure

```
smart-campus-waste-classification/
├── app.py                                  # Streamlit app
├── class_names.json                        # ordered class list
├── requirements.txt
├── assets/workflow.svg                     # workflow diagram
├── data/README.md                          # expected dataset layout
├── models/                                 # trained cnn_model.keras goes here
├── notebooks/waste_classification_colab.ipynb
├── outputs/                                # metrics.json, report, plots
└── src/
    ├── common.py                           # classes, preprocessing, disposal tips
    ├── train.py                            # CLI training + evaluation
    └── predict.py                          # CLI single-image prediction
```

## Dataset

This project is designed for the public **Garbage Classification (12 classes)**
dataset on Kaggle (~15,000 household-waste images across the 12 categories
above): <https://www.kaggle.com/datasets/mostafaabla/garbage-classification>

Downloading it requires a free Kaggle account. The dataset itself is **not**
included in this repository (size + licensing); see `data/README.md` for the
expected folder layout. Any image dataset with the same 12 class folders will
work.

## Train in Google Colab (recommended)

1. Open `notebooks/waste_classification_colab.ipynb` in
   [Google Colab](https://colab.research.google.com/) (File → Upload notebook,
   or open it from GitHub once this project is pushed).
2. Runtime → Change runtime type → **GPU**.
3. Run the cells top to bottom. The notebook walks through downloading the
   dataset from Kaggle (you will upload your own `kaggle.json` API token —
   never commit it), exploring class counts, training the CNN, and evaluating
   on a held-out test set.
4. At the end, download `cnn_model.keras`, `metrics.json` and
   `classification_report.csv` from the Colab session.

## Train locally (alternative)

Requires Python 3.10–3.12 (for TensorFlow compatibility).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/train.py --data-dir data/garbage_classification --epochs 30
```

`--data-dir` accepts either a folder with one sub-folder per class (split
automatically into ~70% train / 15% validation / 15% test, seeded) or a
pre-split `train/ val/ test/` layout.

## Run the Streamlit app

```bash
pip install -r requirements.txt
# place the trained model at models/cnn_model.keras
# (and optionally metrics.json + classification_report.csv in outputs/)
streamlit run app.py
```

If no model is present yet, the app shows a setup screen explaining the steps
above instead of inventing predictions.

Quick CLI check without the app:

```bash
python src/predict.py path/to/photo.jpg
```

## Evaluation

The model is evaluated on a **held-out test set** that is never used for
training or model selection. Training saves:

- `outputs/metrics.json` — test accuracy, weighted precision / recall / F1,
  test-set size, epochs trained, per-class image counts
- `outputs/classification_report.csv` — per-class precision, recall, F1, support
- `outputs/confusion_matrix.png` — where the model confuses categories
  (expect glass colours and paper-vs-cardboard to be the hard cases)
- `outputs/training_history.png` — accuracy/loss curves (overfitting check)

Weighted averages are used because the classes are imbalanced: a plain
accuracy number would mostly reflect the largest classes.

## Results

> **To be filled in after the training run.** This section intentionally
> contains placeholders — the numbers below must come from
> `outputs/metrics.json` produced by actually training this model, not from
> any other project.

| Metric | Value |
|--------|-------|
| Test accuracy | `[YOUR_ACCURACY]%` |
| Weighted precision | `[YOUR_PRECISION]` |
| Weighted recall | `[YOUR_RECALL]` |
| Weighted F1-score | `[YOUR_F1]` |
| Test images | `[YOUR_TEST_COUNT]` |
| Epochs trained | `[YOUR_EPOCHS]` |

Notes to add after training: which classes were hardest (from the confusion
matrix), whether early stopping triggered, and one idea for improvement
(e.g. more augmentation, transfer learning, more data for rare classes).

## Technologies

Python · TensorFlow / Keras · CNN · Streamlit · NumPy · Pandas ·
scikit-learn · Matplotlib · Pillow · Google Colab

## Acknowledgements & disclaimer

The smart-campus waste-segregation concept was inspired by a public project
on the same theme; this implementation — code, architecture choices, app and
documentation — was written independently, and all reported results will come
from training runs of this code. Predictions are model estimates and are not
a substitute for local waste-management rules; batteries and other hazardous
waste must always go through the proper collection route.
