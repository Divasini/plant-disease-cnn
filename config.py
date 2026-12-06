"""
Shared configuration for Plant Disease Detection using CNN mini project.
"""

import os

# ----------------------------------------------------------------------
# Dataset paths
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "PlantVillage")
SAMPLE_DIR = os.path.join(BASE_DIR, "sample_test_images")

# Fallback dataset path in kagglehub cache if symlink is absent
KAGGLEHUB_CACHE_DIR = os.path.expanduser(
    r"~/.cache/kagglehub/datasets/emmarex/plantdisease/versions/1/PlantVillage/PlantVillage"
)

def get_data_dir():
    if os.path.isdir(DATA_DIR):
        return DATA_DIR
    if os.path.isdir(KAGGLEHUB_CACHE_DIR):
        return KAGGLEHUB_CACHE_DIR
    return DATA_DIR

# Where trained model / plots / reports get saved
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# Image + Training Hyperparameters
# ----------------------------------------------------------------------
IMG_HEIGHT = 128
IMG_WIDTH = 128
CHANNELS = 3
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
SEED = 42

# Output file paths
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "plant_disease_cnn_model.keras")
BEST_WEIGHTS_PATH = os.path.join(OUTPUT_DIR, "best_weights.weights.h5")
CLASS_NAMES_PATH = os.path.join(OUTPUT_DIR, "class_names.txt")
CLASS_NAMES_JSON = os.path.join(OUTPUT_DIR, "class_names.json")
HISTORY_PLOT_PATH = os.path.join(OUTPUT_DIR, "training_history.png")
CONF_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
METRICS_JSON_PATH = os.path.join(OUTPUT_DIR, "evaluation_metrics.json")
