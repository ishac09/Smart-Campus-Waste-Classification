# Resume & Interview Guide — Smart Campus Waste Classification

> ⚠️ Fill in every `[YOUR_...]` placeholder from **your own** training run
> (`outputs/metrics.json`) before using any of this. Do not copy metrics from
> any other project — interviewers ask how you got the number, and "I trained
> it in Colab, here is the confusion matrix" is the only answer that works.

## Resume entry (paste-ready, after training)

**Waste Classification for Smart Campus Waste Management** | Python, CNN,
TensorFlow, Keras, Streamlit, NumPy, Google Colab
GitHub: https://github.com/ishac09/Smart-Campus-Waste-Classification *(update after pushing)*

- Designed and trained a custom CNN in Python (TensorFlow/Keras) to classify
  waste images into 12 categories (battery, biological, glass, cardboard,
  clothes, metal, paper, plastic, shoes, trash, etc.) for smart-campus
  segregation.
- Preprocessed and analysed an imbalanced image dataset (~[YOUR_DATASET_SIZE]
  images): resizing/normalisation, data augmentation, stratified
  train/validation/test split and inverse-frequency class weights.
- Achieved **[YOUR_ACCURACY]% test accuracy** (weighted precision
  [YOUR_PRECISION], recall [YOUR_RECALL], F1 [YOUR_F1]) on [YOUR_TEST_COUNT]
  held-out test images; analysed errors with a confusion matrix.
- Developed an interactive Streamlit web app with image upload/camera input,
  top-3 real-time predictions with confidence scores, per-category disposal
  recommendations, and a model-analytics page.

**Shorter version (2 bullets):**

- Built a custom CNN (TensorFlow/Keras, trained on Google Colab) classifying
  waste into 12 categories; **[YOUR_ACCURACY]% test accuracy**, weighted F1
  [YOUR_F1], with augmentation and class weights handling dataset imbalance.
- Deployed it as a Streamlit app with image upload, top-3 predictions and
  disposal recommendations, plus an analytics page showing per-class metrics.

**Skills line additions:** TensorFlow/Keras, CNNs, image classification,
data augmentation, model evaluation (precision/recall/F1, confusion matrix),
Streamlit, Google Colab.

## 60-second pitch

"On a campus, most recyclable waste ends up in the wrong bin because people
don't know which category an item belongs to. I built a system that takes a
photo of an item and classifies it into one of 12 waste categories — things
like plastic, metal, the three glass colours, clothes, batteries — and then
tells you how to dispose of it. I trained a custom CNN in TensorFlow/Keras on
Google Colab using a public garbage-classification dataset of about
[YOUR_DATASET_SIZE] images. The dataset is imbalanced — clothes has several
times more images than brown glass — so I used class weights and data
augmentation, and I evaluated on a held-out test set using weighted
precision, recall and F1, not just accuracy. It reached [YOUR_ACCURACY]%
test accuracy. Then I deployed it as a Streamlit app where you upload a photo
and get the top-3 predictions with confidences and a disposal recommendation.
The hardest classes were [YOUR_HARDEST_CLASSES, e.g. the glass colours],
which makes sense because they differ mainly in tint."

## Likely interview questions (and how to answer)

**Why a CNN instead of a classical ML model?**
Images have spatial structure — edges, textures, shapes. Convolutional layers
learn local features and share weights across the image, so the model is
translation-tolerant and needs far fewer parameters than flattening pixels
into a dense network or hand-engineering features.

**Walk me through your architecture.**
Input 224×224×3 → augmentation layers (training only) → four conv blocks
(32/64/128/256 filters, two 3×3 convs each with batch norm + ReLU, max-pool,
dropout) → global average pooling → 256-unit dense + dropout 0.5 → 12-way
softmax. Filters double as spatial size halves, so deeper layers see larger,
more abstract patterns. Global average pooling instead of flatten keeps the
parameter count down.

**How did you handle class imbalance?**
First I measured it (class-count chart in the notebook). Then inverse-
frequency class weights in `model.fit`, augmentation, and weighted
precision/recall/F1 for evaluation so big classes can't hide poor performance
on small ones. The per-class report shows exactly which rare classes suffer.

**How did you prevent overfitting?**
Augmentation, dropout (0.25 in blocks, 0.5 before the head), batch
normalisation, early stopping on validation loss with best-weight restore,
learning-rate reduction on plateau, and a separate test set touched only once
at the end. Mention what your training curves actually showed.

**Precision vs recall — which matters here?**
Precision: of the items predicted as X, how many really were X. Recall: of
the real X items, how many did we catch. For batteries, recall matters most —
missing a battery (false negative) sends hazardous waste to landfill, while a
false alarm just costs a manual check. For recyclables, low precision
contaminates a recycling stream. That trade-off is why I report per-class
numbers, not one accuracy figure.

**Why is accuracy alone not enough?**
With imbalanced classes, always predicting the majority class can look
decent while being useless. Weighted F1 and the confusion matrix show real
behaviour per category.

**What does the confusion matrix tell you?**
Be ready with your actual top confusions — typically brown/green/white glass
(colour tint under varied lighting) and paper vs cardboard (similar texture).
Say what you'd try next: colour-focused augmentation, more glass examples,
or transfer learning from a pretrained backbone (e.g. MobileNetV2).

**Why 224×224 and normalisation to [0, 1]?**
224×224 is a standard input size balancing detail vs compute; normalising
keeps activations in a stable range so gradient descent converges reliably.
The same preprocessing is shared between training and the app
(`src/common.py`) to avoid train/serve skew.

**How is it deployed?**
Streamlit app loads the saved `.keras` model, preprocesses the uploaded or
camera image identically to training, shows top-3 softmax probabilities and a
rule-based disposal recommendation per category. If the model file is
missing, the app shows a setup state rather than fake output.

**What would you improve with more time?**
Transfer learning, collecting campus-specific photos (domain shift is real —
dataset photos are cleaner than a hostel dustbin), quantising the model for
on-device inference, and a feedback loop where corrected predictions become
new training data.

## Your training checklist (do this yourself in Colab)

- [ ] Create a free Kaggle account; download your API token (`kaggle.json`)
      from Kaggle → Settings → API. Never commit it to GitHub.
- [ ] Open `notebooks/waste_classification_colab.ipynb` in Colab, set the
      runtime to GPU, run all cells.
- [ ] Check the class-count chart — note the imbalance in your own words.
- [ ] Let training run; watch val_accuracy/val_loss. Note whether early
      stopping triggered and at which epoch.
- [ ] Record from the final cells: test accuracy, weighted precision /
      recall / F1, test image count, epochs trained.
- [ ] Look at the confusion matrix: write down your top 2–3 confusions.
- [ ] Download `cnn_model.keras`, `metrics.json`,
      `classification_report.csv`, `confusion_matrix.png`,
      `training_history.png`.
- [ ] Put the model in `models/`, metrics/plots in `outputs/`, run
      `streamlit run app.py`, and test it on 5 photos you take yourself.
      Note where it fails — that's interview gold.
- [ ] Fill the placeholders in `README.md` (Results) and in this guide.
- [ ] Send the metrics (and model file if you want it in the repo — note it
      may need Git LFS if over 100 MB) back to Muse for the README/resume
      update and GitHub push.
