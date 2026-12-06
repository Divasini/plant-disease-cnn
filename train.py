"""
Training script for Plant Disease Detection using CNN.

Supports:
- Custom Deep CNN (Convolution + BatchNorm + MaxPool + Dropout)
- Transfer Learning (MobileNetV2 pretrained on ImageNet)

Usage:
    python train.py --model custom --epochs 12
    python train.py --model mobilenet --epochs 8
"""

import argparse
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf

import config
from data_preprocessing import get_datasets
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train Plant Disease CNN")
    parser.add_argument(
        "--model",
        type=str,
        default="mobilenet",
        choices=["custom", "mobilenet"],
        help="Architecture to train: 'custom' or 'mobilenet' (transfer learning)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.EPOCHS,
        help=f"Number of training epochs (default: {config.EPOCHS})",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=config.BATCH_SIZE,
        help=f"Batch size (default: {config.BATCH_SIZE})",
    )
    parser.add_argument(
        "--limit_batches",
        type=int,
        default=None,
        help="Optional: limit batches per epoch for quick testing/training",
    )
    return parser.parse_args()


def plot_history(history, save_path):
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(14, 5))

    # Accuracy subplot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, "b-o", label="Training Accuracy", linewidth=2)
    plt.plot(epochs_range, val_acc, "g-s", label="Validation Accuracy", linewidth=2)
    plt.title("Model Accuracy Across Epochs", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right")

    # Loss subplot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, "r-o", label="Training Loss", linewidth=2)
    plt.plot(epochs_range, val_loss, "m-s", label="Validation Loss", linewidth=2)
    plt.title("Model Loss Across Epochs", fontsize=14, fontweight="bold")
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved training curves to: {save_path}")


def main():
    args = parse_args()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    print("=" * 65)
    print("=== PLANT DISEASE DETECTION USING CNN - TRAINING PIPELINE ===")
    print(f"   Architecture : {args.model.upper()}")
    print(f"   Epochs       : {args.epochs}")
    print(f"   Batch Size   : {args.batch_size}")
    print("=" * 65)

    print("\n[1/4] Loading and preparing dataset...")
    train_ds, val_ds, class_names = get_datasets(
        batch_size=args.batch_size,
        subset_limit=args.limit_batches,
    )
    num_classes = len(class_names)
    print(f"Discovered {num_classes} classes.")

    # Save class names in both plain text and JSON formats
    with open(config.CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(class_names))

    with open(config.CLASS_NAMES_JSON, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"Saved class labels to {config.CLASS_NAMES_PATH} and {config.CLASS_NAMES_JSON}")

    print(f"\n[2/4] Building {args.model.upper()} model for {num_classes} classes...")
    model = build_model(num_classes=num_classes, model_type=args.model)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            config.MODEL_SAVE_PATH,
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print(f"\n[3/4] Training {args.model.upper()} model...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    print("\n[4/4] Generating evaluation plots & saving final metrics...")
    plot_history(history, config.HISTORY_PLOT_PATH)

    val_loss, val_acc = model.evaluate(val_ds, verbose=1)
    print("\n" + "=" * 65)
    print(">>> Training Completed Successfully!")
    print(f"   Validation Accuracy : {val_acc * 100:.2f}%")
    print(f"   Validation Loss     : {val_loss:.4f}")
    print(f"   Trained Model Saved : {config.MODEL_SAVE_PATH}")
    print("=" * 65)

    # Save metrics summary
    metrics = {
        "model_type": args.model,
        "epochs_trained": len(history.history["accuracy"]),
        "final_train_accuracy": float(history.history["accuracy"][-1]),
        "final_val_accuracy": float(val_acc),
        "final_val_loss": float(val_loss),
        "num_classes": num_classes,
        "classes": class_names,
    }
    with open(config.METRICS_JSON_PATH, "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
