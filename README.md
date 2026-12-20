# ♻️ Smart Campus Waste Classification

A convolutional neural network (CNN) that classifies a photo of a waste
item into one of **12 categories** and tells you how to dispose of it — built
to make waste segregation on a campus faster and less guessy. The reported
model uses **MobileNetV2 transfer learning** (ImageNet-pretrained backbone,
frozen; custom classification head trained here) and reached **95.01% test
accuracy** on 2,326 held-out images. A **Streamlit** app serves the model.
A from-scratch custom CNN is also implemented (`--arch custom`, and the
Colab notebook) for comparison / GPU training.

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
   not memorise exact photos. For the reported run, two augmented copies of
   each training image were added to the cached backbone embeddings.
3. **Model** (`src/train.py`, two options):
   - `--arch mobilenetv2` (**reported results**): MobileNetV2 backbone with
     ImageNet weights, frozen, global average pooling to a 1280-d embedding,
     then a trained head — 256-unit dense layer, dropout 0.5, 12-way
     softmax. Embeddings are cached once, so head training is fast on CPU.
   - `--arch custom`: a CNN trained from scratch — four convolutional
     blocks (32 → 64 → 128 → 256 filters; each block: two 3×3 convolutions
     with batch normalisation and ReLU, max-pooling, dropout), global
     average pooling, 256-unit dense + dropout, 12-way softmax.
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
├── models/cnn_model.keras                  # trained model (11 MB, in the zip;
│                                           # not in git — see .gitignore)
├── notebooks/waste_classification_colab.ipynb
├── outputs/                                # metrics.json, report, plots (PNG+SVG)
└── src/
    ├── common.py                           # classes, preprocessing, disposal tips
    ├── train.py                            # CLI training + evaluation
    └── predict.py                          # CLI single-image prediction
```

## Dataset

The public **Garbage Classification (12 classes)** dataset by Mostafa
Mohamed (Kaggle: <https://www.kaggle.com/datasets/mostafaabla/garbage-classification>),
15,520 images in the copy used here across the 12 categories above
(clothes 5,325; shoes 1,977; paper 1,050; biological 985; battery 945;
cardboard 891; plastic 865; white-glass 780; metal 769; trash 697;
green-glass 629; brown-glass 607).

For the reported run the dataset was downloaded on 2026-12-20 from a public
Hugging Face mirror
(`UdaraChamidu/Garbage-Classification-with-12-classes`, no license stated on
the mirror; the original Kaggle page lists an Open Database licence for the
database with contents © the original authors, and the images were partly
web-scraped). The dataset is **not** redistributed in this repository or
zip. See `data/README.md` for the expected folder layout; any image dataset
with the same 12 class folders will work. Exact duplicate images (24, by
MD5) were removed before splitting so no identical photo appears in both
training and test data. Near-duplicates from web scraping may still exist,
so test accuracy is likely optimistic relative to real campus photos.

## Reproduce the reported results (CPU, no Kaggle/Colab needed)

With the dataset folder in place (see `data/README.md`):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/train.py --data-dir data/garbage_classification \
    --arch mobilenetv2 --epochs 60 --augmented-copies 2 --batch-size 32
```

This is the exact configuration behind the Results below (seed 42,
stratified 70/15/15 split: 10,848 train / 2,322 validation / 2,326 test
after deduplication; early stopping stopped head training at epoch 12).
It runs on CPU in roughly 15 minutes because the frozen backbone's
embeddings are cached once.

## Train the custom CNN in Google Colab (alternative)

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
# or the transfer-learning model: add --arch mobilenetv2 --augmented-copies 2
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
- `outputs/confusion_matrix.png` / `.svg` — where the model confuses categories
- `outputs/training_history.png` / `.svg` — accuracy/loss curves (overfitting check)

Weighted averages are used because the classes are imbalanced: a plain
accuracy number would mostly reflect the largest classes.

## Results

From the actual training run recorded in `outputs/metrics.json`
(MobileNetV2 transfer learning, frozen ImageNet backbone, trained head;
224×224 inputs; seed 42; CPU training; early stopping at epoch 12 of 60):

| Metric | Value |
|--------|-------|
| Test accuracy | **95.01%** |
| Weighted precision | 0.952 |
| Weighted recall | 0.950 |
| Weighted F1-score | 0.950 |
| Macro F1-score | 0.928 |
| Test images | 2,326 |
| Epochs trained (head) | 12 (early stopping) |

![Confusion matrix](outputs/confusion_matrix.svg)

![Training history](outputs/training_history.svg)

Hardest classes by F1: white-glass (0.842), plastic (0.860), green-glass
(0.889), metal (0.894) and brown-glass (0.902). The most common confusions
were white-glass → plastic (9), clothes → shoes (7), metal → white-glass
(6), green-glass → plastic (6) and plastic → white-glass (6) — transparent
and reflective materials look alike under varied lighting. Easiest were
clothes (F1 0.990), trash (0.976) and biological (0.973).

Honest caveats: transfer learning from ImageNet does much of the visual
work — this is not a from-scratch CNN result (that option is in the code
and notebook, untrained). The dataset is web-scraped product-style photos,
cleaner than real campus waste, and near-duplicate images may remain after
exact-duplicate removal, so expect lower accuracy on real photos. Next
improvements: fine-tune the top backbone layers, collect campus photos,
and add colour-focused augmentation for the glass classes.

## Technologies

Python · TensorFlow / Keras · MobileNetV2 transfer learning · CNN ·
Streamlit · NumPy · Pandas · scikit-learn · Matplotlib · Pillow

## Acknowledgements & disclaimer

The smart-campus waste-segregation concept was inspired by a public project
on the same theme; this implementation — code, architecture choices, app and
documentation — was written independently, and all reported results come
from the training run of this code recorded in `outputs/metrics.json`. Predictions are model estimates and are not
a substitute for local waste-management rules; batteries and other hazardous
waste must always go through the proper collection route.
