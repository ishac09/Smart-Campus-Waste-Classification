"""Streamlit app for smart-campus waste classification.

Run from the project root:

    streamlit run app.py

The app works in two states:
* Trained model present (models/cnn_model.keras): upload or photograph an
  item and get the top-3 predicted categories, confidences and a disposal
  recommendation. The Analytics page shows the real metrics saved by
  training (outputs/metrics.json + outputs/classification_report.csv).
* No model yet: a clear setup state explaining how to train one. The app
  never invents predictions or metrics.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from common import (  # noqa: E402
    CLASS_SLUGS,
    DEFAULT_CLASS_NAMES_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORT_PATH,
    disposal_recommendation,
    display_name,
    load_class_names,
    preprocess_image,
    top_k_predictions,
)

st.set_page_config(page_title="Smart Campus Waste Classification", page_icon="♻️")


@st.cache_resource(show_spinner="Loading model…")
def load_model(model_path: str):
    from tensorflow import keras

    return keras.models.load_model(model_path)


def setup_state() -> None:
    st.warning(
        "No trained model found yet, so classification is disabled. "
        "This app does not fake predictions."
    )
    st.markdown(
        """
        **To enable predictions:**

        1. Train the model in Google Colab using
           `notebooks/waste_classification_colab.ipynb` (recommended — free GPU),
           or locally with `python src/train.py --data-dir <dataset folder>`.
        2. Download / copy the trained `cnn_model.keras` into the `models/`
           folder of this project.
        3. Copy `metrics.json` and `classification_report.csv` into `outputs/`
           to populate the Analytics page.
        4. Restart the app (`streamlit run app.py`).
        """
    )


def classify_page() -> None:
    st.header("Classify an item")
    st.write(
        "Upload a photo of a waste item (or use your camera) and the CNN will "
        "predict which of the 12 categories it belongs to, with a disposal "
        "recommendation."
    )
    st.caption("Categories: " + ", ".join(display_name(s) for s in CLASS_SLUGS))

    if not DEFAULT_MODEL_PATH.is_file():
        setup_state()
        return

    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
    image_file = None
    if source == "Upload":
        image_file = st.file_uploader(
            "Choose an image", type=["jpg", "jpeg", "png"]
        )
    else:
        image_file = st.camera_input("Take a photo of the item")

    if image_file is None:
        st.info("Add an image to see a prediction.")
        return

    image = Image.open(image_file)
    st.image(image, caption="Your image", use_container_width=True)

    class_names = load_class_names(DEFAULT_CLASS_NAMES_PATH)
    try:
        model = load_model(str(DEFAULT_MODEL_PATH))
    except Exception as exc:  # corrupt/incompatible model file
        st.error(f"Could not load the model at {DEFAULT_MODEL_PATH}: {exc}")
        return

    probabilities = model.predict(preprocess_image(image), verbose=0)[0]
    results = top_k_predictions(probabilities, class_names, k=3)

    best_slug, best_name, best_confidence = results[0]
    st.success(f"**{best_name}** — {best_confidence:.1%} confidence")
    st.markdown(f"**Disposal recommendation:** {disposal_recommendation(best_slug)}")

    st.subheader("Top 3 predictions")
    for slug, name, confidence in results:
        st.write(f"{name}")
        st.progress(float(confidence), text=f"{confidence:.1%}")

    st.caption(
        "Predictions are model estimates. Always follow your campus / "
        "municipal segregation rules, especially for batteries and other "
        "hazardous waste."
    )


def analytics_page() -> None:
    st.header("Model analytics")
    if not DEFAULT_METRICS_PATH.is_file():
        st.warning(
            "No metrics file found yet (outputs/metrics.json). Train the model "
            "first — real test metrics will appear here automatically. "
            "Nothing is hard-coded."
        )
        setup_state()
        return

    metrics = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test accuracy", f"{metrics.get('test_accuracy', 0):.1%}")
    col2.metric("Weighted precision", f"{metrics.get('weighted_precision', 0):.3f}")
    col3.metric("Weighted recall", f"{metrics.get('weighted_recall', 0):.3f}")
    col4.metric("Weighted F1", f"{metrics.get('weighted_f1', 0):.3f}")
    st.caption(
        f"Evaluated on {metrics.get('test_images', '?')} held-out test images "
        f"after {metrics.get('epochs_trained', '?')} epochs."
    )

    if DEFAULT_REPORT_PATH.is_file():
        import pandas as pd

        report = pd.read_csv(DEFAULT_REPORT_PATH)
        st.subheader("Per-class performance")
        st.dataframe(report, use_container_width=True)
        class_rows = report[report["class"].isin(CLASS_SLUGS)]
        if not class_rows.empty:
            st.bar_chart(class_rows.set_index("class")["f1-score"])

    for filename, caption in [
        ("confusion_matrix.png", "Confusion matrix (test set)"),
        ("training_history.png", "Training history"),
    ]:
        plot_path = DEFAULT_METRICS_PATH.parent / filename
        if plot_path.is_file():
            st.image(str(plot_path), caption=caption, use_container_width=True)


def about_page() -> None:
    st.header("About this project")
    st.markdown(
        """
        A custom convolutional neural network (TensorFlow/Keras) trained to
        classify campus waste into 12 categories — battery, biological,
        brown glass, cardboard, clothes, green glass, metal, paper, plastic,
        shoes, trash and white glass — so items can be routed to the right
        bin or collection point.

        **Workflow:** photo → resize to 224×224 and normalise → CNN →
        top-3 categories with confidence → disposal recommendation.

        Training is done in Google Colab (see
        `notebooks/waste_classification_colab.ipynb`); this Streamlit app is
        the deployment / demo layer. Evaluation uses a held-out test set and
        reports accuracy plus weighted precision, recall and F1 — see the
        Analytics page for the numbers from the actual training run.
        """
    )


def main() -> None:
    st.title("♻️ Smart Campus Waste Classification")
    page = st.sidebar.radio("Page", ["Classify", "Analytics", "About"])
    if page == "Classify":
        classify_page()
    elif page == "Analytics":
        analytics_page()
    else:
        about_page()


if __name__ == "__main__":
    main()
