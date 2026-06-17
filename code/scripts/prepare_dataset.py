"""
prepare_dataset.py
------------------
Downloads open-access datasets from Roboflow for all 3 categories
and organizes them into YOLO format.

Also merges your downloaded CCTV images from samar.iitk.ac.in
into the training set.

Usage:
    python scripts/prepare_dataset.py --images_dir "C:/Users/Dell/Downloads/images"
"""

import os
import shutil
import argparse
import random
from pathlib import Path
from tqdm import tqdm

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATASETS = {
    "construction_waste": {
        "roboflow_url": "https://universe.roboflow.com/ds/PLACEHOLDER_CONSTRUCTION",
        "classes": ["small_debris", "large_debris"],
    },
    "garbage_road": {
        "roboflow_url": "https://universe.roboflow.com/ds/PLACEHOLDER_GARBAGE",
        "classes": ["household_waste", "industrial_waste", "organic_waste",
                    "bottles_containers", "discarded_furniture"],
    },
    "overflowing_dustbin": {
        "roboflow_url": "https://universe.roboflow.com/ds/PLACEHOLDER_DUSTBIN",
        "classes": ["unattended_trash_bags", "overflowing_bin"],
    },
}

SPLIT = (0.8, 0.1, 0.1)  # train / val / test


def make_dirs(base):
    """Create YOLO dataset folder structure."""
    for split in ["train", "val", "test"]:
        (base / "images" / split).mkdir(parents=True, exist_ok=True)
        (base / "labels" / split).mkdir(parents=True, exist_ok=True)
    print(f"  Created folder structure at {base}")


def split_files(files, split=SPLIT):
    """Randomly split file list into train/val/test."""
    random.shuffle(files)
    n = len(files)
    t = int(n * split[0])
    v = int(n * (split[0] + split[1]))
    return files[:t], files[t:v], files[v:]


def copy_cctv_images(images_dir, dataset_name, base_out):
    """
    Copy your CCTV images from samar.iitk.ac.in into the dataset.
    These go into the train split as unlabelled images.
    NOTE: You will need to label them using a tool like Label Studio or Roboflow.
    """
    src = Path(images_dir)
    if not src.exists():
        print(f"  [SKIP] CCTV images dir not found: {src}")
        return 0

    # Collect all jpg files recursively
    all_images = list(src.rglob("*.jpg")) + list(src.rglob("*.png"))
    if not all_images:
        print(f"  [SKIP] No images found in {src}")
        return 0

    dest = base_out / "images" / "train"
    count = 0
    for img in tqdm(all_images, desc=f"  Copying CCTV images → {dataset_name}"):
        shutil.copy2(img, dest / img.name)
        count += 1

    print(f"  Copied {count} CCTV images to {dest}")
    print(f"  ⚠️  These images need labels! Use Label Studio or Roboflow to annotate them.")
    return count


def download_roboflow_dataset(dataset_name, dest_dir):
    """
    Instructions for downloading datasets from Roboflow.
    Replace the API keys and dataset IDs with your actual ones from:
    https://universe.roboflow.com
    """
    print(f"\n  To download the {dataset_name} dataset:")
    print(f"  1. Go to https://universe.roboflow.com")
    print(f"  2. Search for '{dataset_name.replace('_', ' ')}'")
    print(f"  3. Click 'Download' → choose 'YOLOv8' format")
    print(f"  4. Extract into: dataset/{dataset_name}/")
    print(f"  OR use the Roboflow Python package:")
    print(f"     pip install roboflow")
    print(f"     # Then follow the code snippet from the dataset page")


def main(images_dir):
    base = Path("dataset")

    for name in DATASETS:
        print(f"\n{'='*50}")
        print(f"Setting up: {name}")
        print(f"{'='*50}")

        out = base / name
        make_dirs(out)
        download_roboflow_dataset(name, out)

        if images_dir:
            copy_cctv_images(images_dir, name, out)

    print("\n" + "="*50)
    print("✅ Dataset folders created!")
    print("\nNext steps:")
    print("1. Download datasets from Roboflow links above")
    print("2. Label your CCTV images if not already labelled")
    print("3. Run: python scripts/train_all.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", type=str, default=None,
                        help="Path to downloaded CCTV images folder")
    args = parser.parse_args()
    main(args.images_dir)
