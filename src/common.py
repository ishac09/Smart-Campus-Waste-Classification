"""Shared constants and preprocessing for the waste classification project.

This module deliberately avoids importing TensorFlow so that the Streamlit
app, the CLI predictor and the smoke tests can reuse the same definitions
without paying the TensorFlow import cost until a model is actually loaded.
"""

from __future__ import annotations

import json
from pathlib import Path

# Canonical class order. This is alphabetical, which matches the order that
# tf.keras.utils.image_dataset_from_directory assigns when it discovers the
# class sub-folders of a dataset directory, so folder names in the dataset
# must match these slugs exactly (lowercase, hyphenated).
CLASS_SLUGS = [
    "battery",
    "biological",
    "brown-glass",
    "cardboard",
    "clothes",
    "green-glass",
    "metal",
    "paper",
    "plastic",
    "shoes",
    "trash",
    "white-glass",
]

DISPLAY_NAMES = {
    "battery": "Battery",
    "biological": "Biological / Organic",
    "brown-glass": "Brown Glass",
    "cardboard": "Cardboard",
    "clothes": "Clothes",
    "green-glass": "Green Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "shoes": "Shoes",
    "trash": "General Trash",
    "white-glass": "White Glass",
}

# Practical, campus-oriented disposal guidance for each category. Local
# municipal / campus rules always take precedence over these suggestions.
DISPOSAL_RECOMMENDATIONS = {
    "battery": (
        "Hazardous waste: never put batteries in general or recycling bins. "
        "Tape the terminals and drop them at a battery / e-waste collection point."
    ),
    "biological": (
        "Wet / organic waste: put food scraps and other biodegradable material "
        "in the green wet-waste bin so it can be composted."
    ),
    "brown-glass": (
        "Glass recycling: empty and rinse the bottle/jar, remove the cap, and "
        "place it in the glass-recycling bin. Wrap broken glass and label it."
    ),
    "cardboard": (
        "Paper recycling: flatten boxes, keep them dry, and remove tape or "
        "plastic lining before placing them in the paper/cardboard bin."
    ),
    "clothes": (
        "Textile reuse first: donate wearable clothes. Worn-out fabric goes to "
        "a textile-recycling collection, not the general bin."
    ),
    "green-glass": (
        "Glass recycling: empty and rinse, remove the cap, and place it in the "
        "glass-recycling bin. Wrap broken glass and label it."
    ),
    "metal": (
        "Metal recycling: rinse cans and containers and place them in the "
        "metal / dry-waste recycling bin. Sharp edges should be wrapped."
    ),
    "paper": (
        "Paper recycling: keep paper clean and dry and place it in the paper "
        "bin. Greasy or food-soiled paper goes to wet/general waste instead."
    ),
    "plastic": (
        "Plastic recycling: empty, rinse and crush bottles/containers, then "
        "place them in the plastic / dry-waste bin. Check the resin code if "
        "your campus accepts only certain plastics."
    ),
    "shoes": (
        "Reuse first: donate wearable pairs. Damaged shoes go to a textile / "
        "footwear collection point where available, otherwise general waste."
    ),
    "trash": (
        "General waste: this item does not fit a recycling stream here, so it "
        "goes in the general (non-recyclable) bin. If it contains chemicals, "
        "batteries or medical waste, use the hazardous-waste route instead."
    ),
    "white-glass": (
        "Glass recycling: empty and rinse, remove the cap, and place it in the "
        "glass-recycling bin. Wrap broken glass and label it."
    ),
}

IMG_SIZE = (224, 224)  # (height, width) expected by the CNN
NUM_CLASSES = len(CLASS_SLUGS)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "cnn_model.keras"
DEFAULT_CLASS_NAMES_PATH = PROJECT_ROOT / "class_names.json"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "outputs" / "classification_report.csv"


def display_name(slug: str) -> str:
    """Human-readable label for a class slug (falls back to title case)."""
    return DISPLAY_NAMES.get(slug, slug.replace("-", " ").title())


def disposal_recommendation(slug: str) -> str:
    """Disposal guidance for a class slug."""
    return DISPOSAL_RECOMMENDATIONS.get(
        slug,
        "Follow your campus / municipal waste-segregation rules for this item.",
    )


def load_class_names(path: Path | str = DEFAULT_CLASS_NAMES_PATH) -> list[str]:
    """Load the ordered class list saved at training time.

    Falls back to the canonical CLASS_SLUGS order if the file is missing or
    unreadable, so the app can still render its setup state.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            names = data.get("class_names", [])
        else:
            names = data
        names = [str(n) for n in names]
        if names:
            return names
    except (OSError, ValueError):
        pass
    return list(CLASS_SLUGS)


def preprocess_image(image, img_size: tuple[int, int] = IMG_SIZE):
    """Convert a PIL image to a model-ready batch array.

    Steps (identical in training, the CLI predictor and the app):
    convert to RGB -> resize to 224x224 -> scale pixels to [0, 1] ->
    add the batch dimension. Returns a float32 NumPy array of shape
    (1, 224, 224, 3).
    """
    import numpy as np
    from PIL import Image

    if not isinstance(image, Image.Image):
        raise TypeError("preprocess_image expects a PIL.Image.Image")
    height, width = img_size
    rgb = image.convert("RGB").resize((width, height))
    array = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def top_k_predictions(probabilities, class_names, k: int = 3):
    """Return the top-k (slug, display_name, confidence) tuples, best first."""
    probs = [float(p) for p in probabilities]
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    results = []
    for idx in order[: max(1, k)]:
        slug = class_names[idx] if idx < len(class_names) else f"class-{idx}"
        results.append((slug, display_name(slug), probs[idx]))
    return results
