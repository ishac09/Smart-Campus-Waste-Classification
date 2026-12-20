"""Predict the waste category of a single image from the command line.

Usage (from the project root, after training):

    python src/predict.py path/to/photo.jpg
    python src/predict.py path/to/photo.jpg --top-k 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_MODEL_PATH,
    disposal_recommendation,
    load_class_names,
    preprocess_image,
    top_k_predictions,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a JPG/PNG image.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--class-names", type=Path, default=DEFAULT_CLASS_NAMES_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if not args.image.is_file():
        parser.error(f"image not found: {args.image}")
    if not args.model.is_file():
        print(
            f"No trained model found at {args.model}.\n"
            "Train one first (see README: Google Colab steps, or "
            "`python src/train.py --data-dir <dataset>`), then place the "
            "saved cnn_model.keras in the models/ folder."
        )
        return 1

    from PIL import Image
    from tensorflow import keras

    class_names = load_class_names(args.class_names)
    model = keras.models.load_model(args.model)
    batch = preprocess_image(Image.open(args.image))
    probabilities = model.predict(batch, verbose=0)[0]

    results = top_k_predictions(probabilities, class_names, k=args.top_k)
    print(f"Predictions for {args.image}:")
    for rank, (slug, name, confidence) in enumerate(results, start=1):
        print(f"  {rank}. {name} ({slug}) — {confidence:.1%}")
    best_slug = results[0][0]
    print(f"\nDisposal recommendation: {disposal_recommendation(best_slug)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
