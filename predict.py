"""
Inference script for PlantCare AI: Plant Disease Detection using CNN.
Loads the trained model and performs disease diagnosis on any leaf image,
providing confidence scores, top-3 candidates, and agricultural treatment recommendations.

Usage:
    python predict.py path/to/leaf_image.jpg
"""

import json
import os
import sys
import numpy as np
import tensorflow as tf

import config
from disease_info import get_disease_details

_CACHED_MODEL = None
_CACHED_CLASS_NAMES = None


def load_class_names():
    """Loads class names from JSON or text file."""
    global _CACHED_CLASS_NAMES
    if _CACHED_CLASS_NAMES is not None:
        return _CACHED_CLASS_NAMES

    if os.path.isfile(config.CLASS_NAMES_JSON):
        with open(config.CLASS_NAMES_JSON, "r", encoding="utf-8") as f:
            _CACHED_CLASS_NAMES = json.load(f)
            return _CACHED_CLASS_NAMES

    if os.path.isfile(config.CLASS_NAMES_PATH):
        with open(config.CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            _CACHED_CLASS_NAMES = [line.strip() for line in f if line.strip()]
            return _CACHED_CLASS_NAMES

    data_dir = config.get_data_dir()
    if os.path.isdir(data_dir):
        _CACHED_CLASS_NAMES = sorted([
            d for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d))
        ])
        return _CACHED_CLASS_NAMES

    raise FileNotFoundError("Could not find class names file or dataset folder.")


def load_model():
    """Loads and caches the trained Keras CNN model."""
    global _CACHED_MODEL
    if _CACHED_MODEL is not None:
        return _CACHED_MODEL

    if not os.path.isfile(config.MODEL_SAVE_PATH):
        raise FileNotFoundError(
            f"Model file '{config.MODEL_SAVE_PATH}' not found.\n"
            f"Please run 'python train.py' to train the model first."
        )

    _CACHED_MODEL = tf.keras.models.load_model(config.MODEL_SAVE_PATH)
    return _CACHED_MODEL


def predict_image(image_path):
    """
    Runs CNN inference on an image and returns full diagnostic information
    matching the PlantCare AI API specification.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Input image '{image_path}' does not exist.")

    model = load_model()
    class_names = load_class_names()

    # Load and preprocess image
    img = tf.keras.utils.load_img(
        image_path,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
    )
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, H, W, C)

    raw_preds = model.predict(img_array, verbose=0)[0]
    # Ensure raw_preds sums to 1.0 (probabilities)
    probs = tf.nn.softmax(raw_preds).numpy() if not np.isclose(raw_preds.sum(), 1.0, atol=1e-3) else raw_preds

    top_idx = int(np.argmax(probs))
    predicted_class = class_names[top_idx]
    confidence = float(probs[top_idx] * 100.0)

    # Top-3 predictions
    top3_indices = np.argsort(probs)[-3:][::-1]
    top3 = []
    for idx in top3_indices:
        c_name = class_names[idx]
        info = get_disease_details(c_name)
        top3.append({
            "class_name": c_name,
            "plant": info["plant"],
            "disease": info["disease"],
            "condition": info["condition"],
            "confidence": round(float(probs[idx] * 100.0), 1),
            "is_healthy": info["is_healthy"]
        })

    # Disease info & remedy
    details = get_disease_details(predicted_class)

    result = {
        "plant": details["plant"],
        "disease": details["disease"],
        "condition": details["condition"],
        "status": "Healthy" if details["is_healthy"] else "Diseased",
        "is_healthy": details["is_healthy"],
        "confidence": round(confidence, 1),
        "pathogen": details["pathogen"],
        "cause": details["cause"],
        "symptoms": details["symptoms"],
        "treatment": details["treatment"],
        "prevention": details["prevention"],
        "short_description": details.get("short_description", ""),
        "predicted_class": predicted_class,
        "image_path": image_path,
        "top3": top3,
    }

    return result


def print_prediction_report(result):
    print("\n" + "=" * 65)
    print("=== PLANTCARE AI - CNN DIAGNOSIS REPORT ===")
    print("=" * 65)
    print(f"Image Path   : {result['image_path']}")
    print(f"Plant        : {result['plant']}")
    print(f"Disease      : {result['disease']}")
    print(f"Status       : {result['status']}")
    print(f"Confidence   : {result['confidence']}%")
    print(f"Pathogen     : {result['pathogen']}")
    print("-" * 65)
    print("CAUSE:")
    print(f"   {result['cause']}")
    print("-" * 65)
    print("SYMPTOMS:")
    print(f"   {result['symptoms']}")
    print("-" * 65)
    print("TREATMENT:")
    print(f"   {result['treatment']}")
    print("-" * 65)
    print("PREVENTION:")
    print(f"   {result['prevention']}")
    print("-" * 65)
    print("TOP 3 CANDIDATES:")
    for rank, item in enumerate(result["top3"], 1):
        print(f"   {rank}. {item['disease']}: {item['confidence']}%")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_leaf_image>")
        print("Example: python predict.py sample_test_images/Potato___Late_blight_sample.JPG")
        sys.exit(1)

    image_arg = sys.argv[1]
    res = predict_image(image_arg)
    print_prediction_report(res)
