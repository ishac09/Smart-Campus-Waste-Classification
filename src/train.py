"""Train the custom CNN waste classifier.

Usage (from the project root):

    python src/train.py --data-dir data/garbage_classification --epochs 30

The data directory must contain one sub-folder per class, named exactly as
in src/common.py (battery, biological, brown-glass, ...). Two layouts are
supported:

1. Pre-split:  data-dir/{train,val,test}/<class>/...   (used as-is)
2. Single pool: data-dir/<class>/...                   (split here into
   roughly 70% train / 15% validation / 15% test, deterministically)

Outputs:
    models/cnn_model.keras          best checkpoint (by validation loss)
    class_names.json                ordered class list used by the app
    outputs/metrics.json            test accuracy / weighted P, R, F1, counts
    outputs/classification_report.csv  per-class precision/recall/F1/support
    outputs/training_history.png    accuracy + loss curves
    outputs/confusion_matrix.png    test-set confusion matrix

No metrics are hard-coded anywhere: every number written comes from the
actual training run on your machine / Colab session.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import CLASS_SLUGS, IMG_SIZE, NUM_CLASSES, PROJECT_ROOT  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def count_images_per_class(data_dir: Path) -> dict[str, int]:
    """Count image files under each class folder (searching recursively)."""
    counts: dict[str, int] = {}
    for slug in CLASS_SLUGS:
        total = 0
        for class_dir in data_dir.rglob(slug):
            if class_dir.is_dir():
                total += sum(
                    1
                    for p in class_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
        counts[slug] = total
    return counts


def compute_class_weights(counts: dict[str, int]) -> dict[int, float]:
    """Inverse-frequency class weights so rare classes are not ignored."""
    total = sum(counts.values())
    weights: dict[int, float] = {}
    for idx, slug in enumerate(CLASS_SLUGS):
        n = counts.get(slug, 0)
        weights[idx] = (total / (NUM_CLASSES * n)) if n > 0 else 1.0
    return weights


def build_model(img_size=IMG_SIZE, num_classes=NUM_CLASSES, learning_rate=1e-3):
    """Custom CNN: augmentation -> 4 conv blocks -> dense head.

    Input images are expected to already be scaled to [0, 1] (see
    src/common.py). The augmentation layers are active only during
    training, so the saved model can be used directly for inference.
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.12),
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomContrast(0.15),
        ],
        name="data_augmentation",
    )

    def conv_block(filters: int, name: str):
        return [
            layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1"),
            layers.BatchNormalization(name=f"{name}_bn1"),
            layers.Activation("relu", name=f"{name}_relu1"),
            layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2"),
            layers.BatchNormalization(name=f"{name}_bn2"),
            layers.Activation("relu", name=f"{name}_relu2"),
            layers.MaxPooling2D(name=f"{name}_pool"),
            layers.Dropout(0.25, name=f"{name}_dropout"),
        ]

    model = keras.Sequential(
        [
            layers.Input(shape=(img_size[0], img_size[1], 3), name="image"),
            data_augmentation,
            *conv_block(32, "block1"),    # 224 -> 112
            *conv_block(64, "block2"),    # 112 -> 56
            *conv_block(128, "block3"),   # 56 -> 28
            *conv_block(256, "block4"),   # 28 -> 14
            layers.GlobalAveragePooling2D(name="global_pool"),
            layers.Dense(256, activation="relu", name="dense"),
            layers.Dropout(0.5, name="dense_dropout"),
            layers.Dense(num_classes, activation="softmax", name="predictions"),
        ],
        name="waste_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _rescale(image, label):
    import tensorflow as tf

    return tf.cast(image, tf.float32) / 255.0, label


def make_datasets(data_dir: Path, batch_size: int, seed: int):
    """Return (train_ds, val_ds, test_ds) using image_dataset_from_directory."""
    import tensorflow as tf

    common_kwargs = dict(
        class_names=CLASS_SLUGS,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="int",
        seed=seed,
    )

    split_dirs = {name: data_dir / name for name in ("train", "val", "test")}
    alt_val = data_dir / "validation"
    if alt_val.is_dir() and not split_dirs["val"].is_dir():
        split_dirs["val"] = alt_val

    if all(d.is_dir() for d in split_dirs.values()):
        print("Detected pre-split layout: train/ val/ test/")
        train_ds = tf.keras.utils.image_dataset_from_directory(
            split_dirs["train"], shuffle=True, **common_kwargs
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            split_dirs["val"], shuffle=False, **common_kwargs
        )
        test_ds = tf.keras.utils.image_dataset_from_directory(
            split_dirs["test"], shuffle=False, **common_kwargs
        )
    else:
        print("Detected single-pool layout: splitting 70/15/15 (seeded).")
        # First carve out 30% as a held-out pool, then split that pool's
        # batches evenly into validation and test. The shared seed makes
        # the two subset calls agree on which files are held out.
        train_ds = tf.keras.utils.image_dataset_from_directory(
            data_dir, validation_split=0.30, subset="training", shuffle=True,
            **common_kwargs,
        )
        held_out = tf.keras.utils.image_dataset_from_directory(
            data_dir, validation_split=0.30, subset="validation", shuffle=True,
            **common_kwargs,
        )
        held_out_batches = held_out.cardinality().numpy()
        if held_out_batches < 2:
            raise ValueError(
                "Dataset is too small to split into train/val/test. "
                "Add more images or provide pre-split train/val/test folders."
            )
        val_batches = held_out_batches // 2
        val_ds = held_out.take(val_batches)
        test_ds = held_out.skip(val_batches)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(_rescale, num_parallel_calls=autotune).cache().prefetch(autotune)
    val_ds = val_ds.map(_rescale, num_parallel_calls=autotune).cache().prefetch(autotune)
    test_ds = test_ds.map(_rescale, num_parallel_calls=autotune).cache().prefetch(autotune)
    return train_ds, val_ds, test_ds


def save_plots(history, y_true, y_pred, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["accuracy"], label="train")
    axes[0].plot(history.history["val_accuracy"], label="validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="train")
    axes[1].plot(history.history["val_loss"], label="validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_history.png", dpi=150)
    plt.close(fig)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_SLUGS).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45
    )
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    np.save(output_dir / "confusion_matrix.npy", cm)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path,
                        help="Folder with one sub-folder per class (or train/val/test).")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model-path", type=Path,
                        default=PROJECT_ROOT / "models" / "cnn_model.keras")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        parser.error(f"data directory not found: {args.data_dir}")

    counts = count_images_per_class(args.data_dir)
    missing = [slug for slug, n in counts.items() if n == 0]
    if missing:
        parser.error(
            "No images found for classes: " + ", ".join(missing)
            + ". Folder names must match exactly: " + ", ".join(CLASS_SLUGS)
        )
    print("Images per class:")
    for slug in CLASS_SLUGS:
        print(f"  {slug:15s} {counts[slug]}")
    class_weights = compute_class_weights(counts)
    print("Class weights:", {CLASS_SLUGS[i]: round(w, 3) for i, w in class_weights.items()})

    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        precision_recall_fscore_support,
    )

    tf.keras.utils.set_random_seed(args.seed)

    train_ds, val_ds, test_ds = make_datasets(args.data_dir, args.batch_size, args.seed)
    model = build_model(learning_rate=args.learning_rate)
    model.summary()

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(args.model_path), monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    # Evaluate the best checkpoint if one was saved, else the final model.
    if args.model_path.exists():
        print(f"Loading best checkpoint from {args.model_path}")
        model = tf.keras.models.load_model(args.model_path)
    else:
        model.save(args.model_path)

    y_true, y_prob = [], []
    for images, labels in test_ds:
        y_true.extend(labels.numpy().tolist())
        y_prob.extend(model.predict(images, verbose=0).tolist())
    y_true = np.array(y_true)
    y_pred = np.argmax(np.array(y_prob), axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
        "test_images": int(len(y_true)),
        "epochs_trained": int(len(history.history["loss"])),
        "class_names": CLASS_SLUGS,
        "images_per_class": counts,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (PROJECT_ROOT / "class_names.json").write_text(
        json.dumps({"class_names": CLASS_SLUGS}, indent=2), encoding="utf-8"
    )

    report = classification_report(
        y_true, y_pred, target_names=CLASS_SLUGS, output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).transpose().reset_index(names="class")
    report_df.to_csv(args.output_dir / "classification_report.csv", index=False)

    save_plots(history, y_true, y_pred, args.output_dir)

    print("\n=== Test results (from this run) ===")
    print(f"Test images:        {metrics['test_images']}")
    print(f"Accuracy:           {metrics['test_accuracy']:.4f}")
    print(f"Weighted precision: {metrics['weighted_precision']:.4f}")
    print(f"Weighted recall:    {metrics['weighted_recall']:.4f}")
    print(f"Weighted F1:        {metrics['weighted_f1']:.4f}")
    print(f"Model saved to:     {args.model_path}")
    print(f"Metrics saved to:   {args.output_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
