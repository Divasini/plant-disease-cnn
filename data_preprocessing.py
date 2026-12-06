"""
Data loading and preprocessing pipeline for Plant Disease Detection.
Loads images from folder-per-class structure, splits into train/validation sets,
and applies data augmentation and prefetching.
"""

import os
import tensorflow as tf
from tensorflow.keras import layers

import config


def get_augmentation_layer():
    """
    Data augmentation layers for training.
    Applies random geometric and photometric transformations to prevent overfitting.
    """
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.1),
            layers.RandomTranslation(0.05, 0.05),
        ],
        name="data_augmentation",
    )


def get_normalization_layer():
    """Rescales pixel values from [0, 255] to [0.0, 1.0]."""
    return layers.Rescaling(1.0 / 255.0, name="rescaling")


def get_datasets(batch_size=None, image_size=None, subset_limit=None):
    """
    Loads training and validation datasets from config.get_data_dir().
    Returns:
        train_ds: Cached and prefetched training dataset
        val_ds: Cached and prefetched validation dataset
        class_names: List of class names (subfolder names)
    """
    data_dir = config.get_data_dir()
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset folder not found at '{data_dir}'.\n"
            f"Ensure data/PlantVillage exists or run python download_data.py"
        )

    b_size = batch_size or config.BATCH_SIZE
    img_size = image_size or (config.IMG_HEIGHT, config.IMG_WIDTH)

    print(f"Loading dataset from: {data_dir}")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=config.VALIDATION_SPLIT,
        subset="training",
        seed=config.SEED,
        image_size=img_size,
        batch_size=b_size,
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=config.VALIDATION_SPLIT,
        subset="validation",
        seed=config.SEED,
        image_size=img_size,
        batch_size=b_size,
        shuffle=False,
    )

    class_names = train_ds.class_names
    print(f"Detected {len(class_names)} classes.")

    if subset_limit:
        train_ds = train_ds.take(subset_limit)
        val_ds = val_ds.take(max(1, subset_limit // 4))

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names
