# Dataset

The dataset is **not** stored in this repository. Download the public
**Garbage Classification (12 classes)** dataset from Kaggle (free account
required):

<https://www.kaggle.com/datasets/mostafaabla/garbage-classification>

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
`src/train.py` splits this automatically into ~70% train / 15% validation /
15% test (seeded, so the split is reproducible).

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
- Keep the dataset out of git (it is covered by `.gitignore`). If you use the
  Colab notebook, it downloads the dataset inside the Colab session using
  your own Kaggle API token.
