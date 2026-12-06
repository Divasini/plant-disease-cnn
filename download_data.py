"""
Dataset setup script for Plant Disease Detection.
Uses kagglehub to download the PlantVillage dataset and links it into data/PlantVillage.

Usage:
    python download_data.py
"""

import os
import sys
import subprocess

import config


def setup_dataset():
    print("=" * 60)
    print("=== Plant Disease Detection - Dataset Setup ===")
    print("=" * 60)

    target_dir = config.DATA_DIR
    if os.path.isdir(target_dir) and len(os.listdir(target_dir)) > 0:
        print(f"[OK] Dataset already present at: {target_dir}")
        print(f"Found {len(os.listdir(target_dir))} class folders.")
        return

    print("Downloading PlantVillage dataset via kagglehub...")
    try:
        import kagglehub
        download_path = kagglehub.dataset_download("emmarex/plantdisease")
        print(f"Downloaded to cache: {download_path}")

        # The clean 15-class subfolder is at PlantVillage/PlantVillage
        candidate = os.path.join(download_path, "PlantVillage", "PlantVillage")
        if not os.path.isdir(candidate):
            candidate = os.path.join(download_path, "PlantVillage")

        os.makedirs(os.path.dirname(target_dir), exist_ok=True)

        # Create Windows junction or symlink
        if sys.platform == "win32":
            cmd = f'cmd /c mklink /J "{target_dir}" "{candidate}"'
            subprocess.run(cmd, shell=True, check=True)
        else:
            os.symlink(candidate, target_dir)

        print(f"[OK] Successfully linked dataset to {target_dir}")
    except Exception as e:
        print(f"[ERROR] Failed to automatically setup dataset: {e}")
        print("Please manually extract PlantVillage into data/PlantVillage")


if __name__ == "__main__":
    setup_dataset()
