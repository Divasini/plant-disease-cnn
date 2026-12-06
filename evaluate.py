"""
Evaluation script for Plant Disease Detection using CNN.
Loads the trained model, computes metrics on the validation dataset,
and produces:
  - Classification Report (Precision, Recall, F1-Score per disease class)
  - Normalized Confusion Matrix Heatmap (outputs/confusion_matrix.png)
  - Top-1 and Top-3 accuracy

Usage:
    python evaluate.py
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

import config
from data_preprocessing import get_datasets


def main():
    if not os.path.isfile(config.MODEL_SAVE_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{config.MODEL_SAVE_PATH}'.\n"
            f"Please run 'python train.py' first."
        )

    print("=" * 65)
    print("=== PLANT DISEASE CNN - MODEL EVALUATION & METRICS REPORT ===")
    print("=" * 65)

    print(f"\n[1/3] Loading trained model from: {config.MODEL_SAVE_PATH}")
    model = tf.keras.models.load_model(config.MODEL_SAVE_PATH)

    print("\n[2/3] Loading validation dataset...")
    _, val_ds, class_names = get_datasets()

    y_true = []
    y_pred_probs = []

    for images, labels in val_ds:
        preds = model.predict(images, verbose=0)
        y_pred_probs.append(preds)
        y_true.extend(labels.numpy())

    y_true = np.array(y_true)
    y_pred_probs = np.vstack(y_pred_probs)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Top-1 & Top-3 Accuracies
    top1_correct = np.sum(y_pred == y_true)
    top1_acc = top1_correct / len(y_true)

    top3_preds = np.argsort(y_pred_probs, axis=1)[:, -3:]
    top3_correct = np.sum([y_true[i] in top3_preds[i] for i in range(len(y_true))])
    top3_acc = top3_correct / len(y_true)

    print("\n" + "=" * 65)
    print(f">> Overall Top-1 Accuracy : {top1_acc * 100:.2f}%")
    print(f">> Overall Top-3 Accuracy : {top3_acc * 100:.2f}%")
    print("=" * 65)

    print("\n[3/3] Detailed Classification Report:")
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
    )
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Confusion Matrix Visualization
    cm = confusion_matrix(y_true, y_pred)
    # Normalized confusion matrix (percentages)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(14, 11))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Normalized Proportion"},
        linewidths=0.5,
    )
    plt.title("Confusion Matrix - Plant Disease Detection CNN", fontsize=15, fontweight="bold", pad=15)
    plt.xlabel("Predicted Disease Class", fontsize=12, fontweight="bold")
    plt.ylabel("True Disease Class", fontsize=12, fontweight="bold")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()
    plt.savefig(config.CONF_MATRIX_PATH, dpi=200)
    plt.close()
    print(f"\nSaved confusion matrix plot to: {config.CONF_MATRIX_PATH}")

    # Save evaluation summary to JSON
    summary = {
        "top1_accuracy": float(top1_acc),
        "top3_accuracy": float(top3_acc),
        "total_validation_samples": int(len(y_true)),
        "classification_report": report_dict,
    }
    with open(config.METRICS_JSON_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved evaluation metrics to: {config.METRICS_JSON_PATH}")


if __name__ == "__main__":
    main()
