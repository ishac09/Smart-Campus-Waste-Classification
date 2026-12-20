# Resume & Interview Guide — Smart Campus Waste Classification

> The numbers below are from the actual training run recorded in
> `outputs/metrics.json` (2026-12-20): **95.01% test accuracy**, weighted
> precision 0.952 / recall 0.950 / F1 0.950 on 2,326 held-out test images.
> Be able to explain *how* — MobileNetV2 transfer learning, not a CNN
> trained from scratch. That honesty is what makes the number defensible.

## Resume entry (paste-ready)

**Waste Classification for Smart Campus Waste Management** | Python,
TensorFlow, Keras, CNN, Streamlit, NumPy
GitHub: https://github.com/ishac09/Smart-Campus-Waste-Classification

- Built a waste-image classifier for smart-campus segregation covering 12
  categories (battery, biological, brown/green/white glass, cardboard,
  clothes, metal, paper, plastic, shoes, trash) using MobileNetV2 transfer
  learning in TensorFlow/Keras (frozen ImageNet backbone, trained
  classification head).
- Preprocessed and analysed an imbalanced 15,520-image dataset:
  deduplication (24 exact duplicates removed), stratified 70/15/15
  train/validation/test split, resizing/normalisation, data augmentation
  and inverse-frequency class weights.
- Achieved **95.01% test accuracy** (weighted precision 0.952, recall
  0.950, F1 0.950) on 2,326 held-out test images; error analysis via
  confusion matrix showed transparent materials (white-glass, plastic,
  green-glass) were the hardest classes.
- Developed an interactive Streamlit web app with image upload/camera
  input, top-3 predictions with confidence scores, per-category disposal
  recommendations, and a model-analytics page.

**Shorter version (2 bullets):**

- Built a 12-category waste classifier (TensorFlow/Keras, MobileNetV2
  transfer learning); **95.01% test accuracy**, weighted F1 0.950 on 2,326
  held-out images, with augmentation and class weights handling dataset
  imbalance.
- Deployed it as a Streamlit app with image upload, top-3 predictions and
  disposal recommendations, plus an analytics page showing per-class metrics.

**Skills line additions:** TensorFlow/Keras, CNNs, transfer learning,
image classification, data augmentation, model evaluation
(precision/recall/F1, confusion matrix), Streamlit.

## 60-second pitch

"On a campus, most recyclable waste ends up in the wrong bin because people
don't know which category an item belongs to. I built a system that takes a
photo of an item and classifies it into one of 12 waste categories — things
like plastic, metal, the three glass colours, clothes, batteries — and then
tells you how to dispose of it. I used transfer learning — a MobileNetV2
backbone pretrained on ImageNet, frozen, with a classification head I
trained in TensorFlow/Keras on a public garbage-classification dataset of
15,520 images. The dataset is imbalanced — clothes has almost nine times
more images than brown glass — so I used class weights and data
augmentation, removed exact duplicate images before splitting, and
evaluated on a held-out test set using weighted precision, recall and F1,
not just accuracy. It reached 95.01% test accuracy on 2,326 test images.
Then I deployed it as a Streamlit app where you upload a photo and get the
top-3 predictions with confidences and a disposal recommendation. The
hardest classes were white glass and plastic, which makes sense because
transparent materials look alike under different lighting."

## Likely interview questions (and how to answer)

**Why a CNN instead of a classical ML model?**
Images have spatial structure — edges, textures, shapes. Convolutional layers
learn local features and share weights across the image, so the model is
translation-tolerant and needs far fewer parameters than flattening pixels
into a dense network or hand-engineering features.

**Walk me through your architecture.**
The reported model is transfer learning: input 224×224×3 → rescale to
[-1, 1] → MobileNetV2 backbone pretrained on ImageNet (frozen, so its
visual features are reused as-is) → global average pooling to a 1280-d
embedding → 256-unit dense + dropout 0.5 → 12-way softmax. Only the head
(~330k parameters) was trained, on cached embeddings plus two augmented
copies of each training image, which is why it trains in minutes on CPU.
The repo also contains a from-scratch custom CNN (four conv blocks,
32→64→128→256 filters) as `--arch custom` / the Colab notebook — be clear
that the 95.01% is the transfer-learning model, not that one. Why transfer
learning? 15k images is small for training a deep CNN from scratch;
ImageNet features (edges, textures, shapes) transfer well to waste items.

**How did you handle class imbalance?**
First I measured it: clothes 5,325 images vs brown-glass 607. Then inverse-
frequency class weights in `model.fit`, augmentation, and weighted
precision/recall/F1 for evaluation so big classes can't hide poor performance
on small ones. The per-class report shows exactly which rare classes suffer.

**How did you prevent overfitting?**
Augmentation, dropout 0.5 in the head, a frozen backbone (far fewer
trainable parameters to overfit with), early stopping on validation loss
with best-weight restore — it stopped at epoch 12 of 60 — learning-rate
reduction on plateau, exact-duplicate removal before splitting, and a
separate test set touched only once at the end. Training accuracy reached
~98.8% vs ~95.1% validation, a small gap; the curves are in
`outputs/training_history.svg`.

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
Your actual top confusions: white-glass → plastic (9 of 116), clothes →
shoes (7), metal → white-glass (6), green-glass → plastic (6), plastic →
white-glass (6). Transparent/reflective materials are the hard cases.
Hardest F1: white-glass 0.842, plastic 0.860, green-glass 0.889. Easiest:
clothes 0.990, trash 0.976, biological 0.973. Next steps: fine-tune the top
backbone layers, colour-focused augmentation, more glass/plastic examples.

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
Fine-tuning the top MobileNetV2 layers end-to-end (the code supports it:
`--finetune-epochs`), collecting campus-specific photos (domain shift is
real — dataset photos are cleaner than a hostel dustbin, so real-world
accuracy will be lower than 95%), quantising the model for on-device
inference, and a feedback loop where corrected predictions become new
training data.

## Status & your checklist

Training is **done** — the model (`models/cnn_model.keras`, 11 MB),
metrics, classification report and plots are in the project, and the
README/resume numbers above come from that run. What remains is making it
yours:

- [ ] Read `outputs/metrics.json` and the confusion matrix; be able to say
      the headline numbers and top confusions without looking.
- [ ] Run the app yourself: `pip install -r requirements.txt`, then
      `streamlit run app.py` (the model is in the project zip; it is not
      in git because of size — see `.gitignore`).
- [ ] Test it on 5 photos you take yourself (a bottle, a battery, a shoe…).
      Note where it fails — that's interview gold, and honest about the
      gap between dataset photos and real campus waste.
- [ ] Re-run training once yourself so you have seen it end to end:
      `python src/train.py --data-dir <dataset> --arch mobilenetv2
      --epochs 60 --augmented-copies 2` (CPU is fine, ~15 minutes), or the
      custom-CNN Colab notebook on a GPU for comparison.
- [ ] Practise the 60-second pitch above out loud, especially the
      transfer-learning explanation.
