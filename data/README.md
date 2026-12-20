# Dataset

The dataset is **not** stored in this repository. It is the public
**Garbage Classification (12 classes)** dataset by Mostafa Mohamed
(Kaggle: <https://www.kaggle.com/datasets/mostafaabla/garbage-classification>,
free account required there). The reported training run used a public
Hugging Face mirror (`UdaraChamidu/Garbage-Classification-with-12-classes`,
downloaded 2026-12-20; no license stated on the mirror, original Kaggle
page lists Open Database for the database with contents © original
authors) — 15,520 images. Do not redistribute the dataset.

## Expected layout

After unzipping, arrange (or point `--data-dir` at) a folder with **one
sub-folder per class**, named exactly like this (lowercase, hyphenated):

```
garbage_classification/
├── battery/
├── biological/
├── brown-glass/
├── cardboard/
├── clothes/
├── green-glass/
├── metal/
├── paper/
├── plastic/
├── shoes/
├── trash/
└── white-glass/
```

Each folder contains `.jpg` / `.jpeg` / `.png` images of that category.
`src/train.py` removes exact duplicate images (MD5), then splits
stratified by class into ~70% train / 15% validation / 15% test (seeded,
so the split is reproducible).

A pre-split layout is also accepted:

```
garbage_classification/
├── train/<class>/...
├── val/<class>/...
└── test/<class>/...
```

## Notes

- If your downloaded folders have different names (e.g. `Brown-glass` or
  `battery` vs `batteries`), rename them to match the list above — the
  training script checks and will tell you which classes it cannot find.
- The classes are imbalanced (e.g. many more `clothes` than `brown-glass`
  images). That is expected; the training script computes class weights.
- Keep the dataset out of git (it is covered by `.gitignore`).
