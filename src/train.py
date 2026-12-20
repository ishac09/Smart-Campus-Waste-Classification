"""Train the waste classifier (custom CNN or MobileNetV2 transfer learning).

Usage (from the project root):

    # Custom CNN from scratch (original architecture, best on a GPU):
    python src/train.py --data-dir data/garbage_classification --epochs 30

    # MobileNetV2 transfer learning (fast on CPU; this is the configuration
    # used for the results reported in README.md):
    python src/train.py --data-dir data/garbage_classification \
        --arch mobilenetv2 --epochs 60 --augmented-copies 2

The data directory must contain one sub-folder per class, named exactly as
in src/common.py (battery, biological, brown-glass, ...). Two layouts are
supported:

1. Pre-split:  data-dir/{train,val,test}/<class>/...   (used as-is)
2. Single pool: data-dir/<class>/...                   (split here into
   roughly 70% train / 15% validation / 15% test, stratified and seeded)

Exact duplicate images (by MD5) are removed before splitting so the same
photo can never appear in both training and test data.

Outputs:
    models/cnn_model.keras             trained end-to-end model
    class_names.json                   ordered class list used by the app
    outputs/metrics.json               test accuracy / weighted P, R, F1, config
    outputs/classification_report.csv  per-class precision/recall/F1/support
    outputs/training_history.png/.svg  accuracy + loss curves
    outputs/confusion_matrix.png/.svg  test-set confusion matrix

No metrics are hard-coded anywhere: every number written comes from the
actual training run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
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


def _class_files(class_dir: Path) -> list[Path]:
    if not class_dir.is_dir():
        return []
    return sorted(
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def collect_splits(data_dir: Path, seed: int, max_train_per_class: int | None):
    """Return ({split: [(path, label), ...]}, duplicates_removed, layout).

    Splits are stratified by class. Exact duplicates (MD5) are dropped,
    keeping the first occurrence in train -> val -> test order, so no
    identical image can leak across splits.
    """
    split_dirs = {name: data_dir / name for name in ("train", "val", "test")}
    if (data_dir / "validation").is_dir() and not split_dirs["val"].is_dir():
        split_dirs["val"] = data_dir / "validation"

    per_split: dict[str, dict[str, list[Path]]] = {}
    if all(d.is_dir() for d in split_dirs.values()):
        layout = "pre-split train/val/test"
        for name, directory in split_dirs.items():
            per_split[name] = {slug: _class_files(directory / slug)
                               for slug in CLASS_SLUGS}
    else:
        layout = "single pool, stratified 70/15/15 split"
        per_split = {"train": {}, "val": {}, "test": {}}
        for idx, slug in enumerate(CLASS_SLUGS):
            files = _class_files(data_dir / slug)
            random.Random(seed + idx).shuffle(files)
            n_test = round(0.15 * len(files))
            n_val = round(0.15 * len(files))
            per_split["test"][slug] = files[:n_test]
            per_split["val"][slug] = files[n_test:n_test + n_val]
            per_split["train"][slug] = files[n_test + n_val:]

    if max_train_per_class:
        for slug in CLASS_SLUGS:
            per_split["train"][slug] = per_split["train"][slug][:max_train_per_class]

    seen: set[str] = set()
    duplicates = 0
    splits: dict[str, list[tuple[Path, int]]] = {}
    for name in ("train", "val", "test"):
        items: list[tuple[Path, int]] = []
        for idx, slug in enumerate(CLASS_SLUGS):
            for path in per_split[name][slug]:
                digest = hashlib.md5(path.read_bytes()).hexdigest()
                if digest in seen:
                    duplicates += 1
                    continue
                seen.add(digest)
                items.append((path, idx))
        random.Random(seed).shuffle(items)
        splits[name] = items
    return splits, duplicates, layout


def make_dataset(items, batch_size: int, img_size, shuffle: bool, seed: int):
    """tf.data pipeline: decode -> resize -> scale to [0, 1]."""
    import tensorflow as tf

    paths = [str(p) for p, _ in items]
    labels = [label for _, label in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(items), seed=seed, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, img_size)
        image.set_shape((img_size[0], img_size[1], 3))
        return tf.cast(image, tf.float32) / 255.0, label

    return (ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(batch_size)
              .prefetch(tf.data.AUTOTUNE))


def build_augmentation(name: str = "data_augmentation"):
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.12),
            layers.RandomZoom(0.15),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomContrast(0.15),
        ],
        name=name,
    )


def build_custom_model(img_size=IMG_SIZE, num_classes=NUM_CLASSES,
                       learning_rate=1e-3):
    """Custom CNN: augmentation -> 4 conv blocks -> dense head.

    Input images are expected to already be scaled to [0, 1] (see
    src/common.py). The augmentation layers are active only during
    training, so the saved model can be used directly for inference.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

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
            build_augmentation(),
            *conv_block(32, "block1"),
            *conv_block(64, "block2"),
            *conv_block(128, "block3"),
            *conv_block(256, "block4"),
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


# Backwards-compatible alias.
build_model = build_custom_model


def build_mobilenetv2(img_size=IMG_SIZE, num_classes=NUM_CLASSES,
                      learning_rate=1e-3):
    """MobileNetV2 (ImageNet weights, frozen) + trainable classification head.

    Returns (extractor, head, full_model):
    * extractor maps [0, 1] images to 1280-d embeddings (used to cache
      features so head training is fast on CPU),
    * head is trained on those embeddings,
    * full_model is the end-to-end image -> prediction model that gets
      saved; its head weights are copied from the trained head.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    base = keras.applications.MobileNetV2(
        include_top=False, weights="imagenet",
        input_shape=(img_size[0], img_size[1], 3), pooling="avg",
    )
    base.trainable = False
    # MobileNetV2 preprocessing expects pixels in [-1, 1]; the app and
    # training pipeline supply [0, 1], so rescale inside the model.
    rescale = layers.Rescaling(2.0, offset=-1.0, name="mobilenet_rescale")

    extractor = keras.Sequential(
        [layers.Input(shape=(img_size[0], img_size[1], 3), name="image"),
         rescale, base],
        name="mobilenetv2_extractor",
    )

    head = keras.Sequential(
        [
            layers.Input(shape=(1280,), name="embedding"),
            layers.Dense(256, activation="relu", name="dense"),
            layers.Dropout(0.5, name="dense_dropout"),
            layers.Dense(num_classes, activation="softmax", name="predictions"),
        ],
        name="classification_head",
    )
    head.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    full = keras.Sequential(
        [
            layers.Input(shape=(img_size[0], img_size[1], 3), name="image"),
            build_augmentation(),
            layers.Rescaling(2.0, offset=-1.0, name="mobilenet_rescale"),
            base,
            layers.Dense(256, activation="relu", name="dense"),
            layers.Dropout(0.5, name="dense_dropout"),
            layers.Dense(num_classes, activation="softmax", name="predictions"),
        ],
        name="waste_mobilenetv2",
    )
    return extractor, head, full


def _embeddings(extractor, ds, augmented_copies: int = 0, augmentation=None):
    """Cache frozen-backbone embeddings; optionally add augmented copies."""
    import numpy as np

    features, labels = [], []
    for images, batch_labels in ds:
        features.append(extractor.predict_on_batch(images))
        labels.append(batch_labels.numpy())
        for _ in range(augmented_copies):
            augmented = augmentation(images, training=True)
            features.append(extractor.predict_on_batch(augmented))
            labels.append(batch_labels.numpy())
    return np.concatenate(features), np.concatenate(labels)


def save_plots(history: dict, y_true, y_pred, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history["accuracy"], label="train")
    axes[0].plot(history["val_accuracy"], label="validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history["loss"], label="train")
    axes[1].plot(history["val_loss"], label="validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(output_dir / f"training_history.{ext}", dpi=150)
    plt.close(fig)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_SLUGS).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45
    )
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(output_dir / f"confusion_matrix.{ext}", dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path,
                        help="Folder with one sub-folder per class (or train/val/test).")
    parser.add_argument("--arch", choices=["custom", "mobilenetv2"],
                        default="custom",
                        help="custom CNN from scratch, or MobileNetV2 "
                             "transfer learning (frozen ImageNet backbone).")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE[0],
                        help="Square input size (default 224, matching the app).")
    parser.add_argument("--max-train-per-class", type=int, default=None,
                        help="Optionally cap training images per class.")
    parser.add_argument("--augmented-copies", type=int, default=0,
                        help="mobilenetv2 only: extra augmented copies of "
                             "each training image added to the cached "
                             "embeddings.")
    parser.add_argument("--finetune-epochs", type=int, default=0,
                        help="mobilenetv2 only: after head training, "
                             "fine-tune the top backbone layers end-to-end "
                             "for this many epochs (0 = skip).")
    parser.add_argument("--finetune-layers", type=int, default=30)
    parser.add_argument("--dataset-source", default="",
                        help="Free-text dataset provenance recorded in metrics.json.")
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
    print("Images per class (before dedupe/split):")
    for slug in CLASS_SLUGS:
        print(f"  {slug:15s} {counts[slug]}")

    splits, duplicates, layout = collect_splits(
        args.data_dir, args.seed, args.max_train_per_class
    )
    split_counts = {
        name: {slug: sum(1 for _, label in items if label == idx)
               for idx, slug in enumerate(CLASS_SLUGS)}
        for name, items in splits.items()
    }
    print(f"Layout: {layout}; exact duplicates removed: {duplicates}")
    for name, items in splits.items():
        print(f"  {name}: {len(items)} images")
    class_weights = compute_class_weights(split_counts["train"])
    print("Class weights:", {CLASS_SLUGS[i]: round(w, 3)
                             for i, w in class_weights.items()})

    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        precision_recall_fscore_support,
    )

    tf.keras.utils.set_random_seed(args.seed)
    img_size = (args.img_size, args.img_size)
    train_ds = make_dataset(splits["train"], args.batch_size, img_size, True, args.seed)
    val_ds = make_dataset(splits["val"], args.batch_size, img_size, False, args.seed)
    test_ds = make_dataset(splits["test"], args.batch_size, img_size, False, args.seed)

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6
        ),
    ]

    finetune_epochs_done = 0
    if args.arch == "custom":
        model = build_custom_model(img_size, learning_rate=args.learning_rate)
        model.summary()
        history = model.fit(
            train_ds, validation_data=val_ds, epochs=args.epochs,
            class_weight=class_weights,
            callbacks=[*callbacks, tf.keras.callbacks.ModelCheckpoint(
                filepath=str(args.model_path), monitor="val_loss",
                save_best_only=True)],
        ).history
        if args.model_path.exists():
            model = tf.keras.models.load_model(args.model_path)
        else:
            model.save(args.model_path)
    else:
        extractor, head, model = build_mobilenetv2(
            img_size, learning_rate=args.learning_rate
        )
        print("Caching MobileNetV2 embeddings (frozen ImageNet backbone)...")
        augmentation = build_augmentation("embedding_augmentation")
        x_train, y_train = _embeddings(
            extractor, train_ds, args.augmented_copies, augmentation
        )
        x_val, y_val = _embeddings(extractor, val_ds)
        print(f"Embeddings: train {x_train.shape}, val {x_val.shape}")
        history = head.fit(
            x_train, y_train, validation_data=(x_val, y_val),
            epochs=args.epochs, batch_size=64, class_weight=class_weights,
            callbacks=callbacks,
        ).history
        # Copy the trained head into the end-to-end model and save it.
        model.get_layer("dense").set_weights(head.get_layer("dense").get_weights())
        model.get_layer("predictions").set_weights(
            head.get_layer("predictions").get_weights()
        )
        model.save(args.model_path)

        if args.finetune_epochs > 0:
            base = model.get_layer("mobilenetv2_1.00_224")
            base.trainable = True
            for layer in base.layers[:-args.finetune_layers]:
                layer.trainable = False
            for layer in base.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                loss="sparse_categorical_crossentropy", metrics=["accuracy"],
            )
            print(f"Fine-tuning top {args.finetune_layers} backbone layers...")
            ft_history = model.fit(
                train_ds, validation_data=val_ds, epochs=args.finetune_epochs,
                class_weight=class_weights,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=3, restore_best_weights=True
                    ),
                    tf.keras.callbacks.ModelCheckpoint(
                        filepath=str(args.model_path), monitor="val_loss",
                        save_best_only=True,
                    ),
                ],
            ).history
            finetune_epochs_done = len(ft_history["loss"])
            for key in history:
                history[key] = list(history[key]) + list(ft_history[key])
            model = tf.keras.models.load_model(args.model_path)

    # Evaluate the saved end-to-end model on the held-out test set.
    y_true = np.array([label for _, label in splits["test"]])
    y_prob = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1": float(f1),
        "test_images": int(len(y_true)),
        "epochs_trained": int(len(history["loss"])),
        "class_names": CLASS_SLUGS,
        "images_per_class": counts,
        "split_counts": split_counts,
        "training_config": {
            "architecture": args.arch,
            "backbone": ("MobileNetV2, ImageNet weights, frozen"
                         if args.arch == "mobilenetv2" else "custom CNN"),
            "image_size": list(img_size),
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "layout": layout,
            "duplicates_removed": duplicates,
            "max_train_per_class": args.max_train_per_class,
            "augmented_copies": args.augmented_copies,
            "finetune_epochs": finetune_epochs_done,
            "dataset_source": args.dataset_source,
            "tensorflow_version": tf.__version__,
        },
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
