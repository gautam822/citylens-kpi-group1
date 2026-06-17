"""
download_datasets.py
--------------------
Downloads all 3 open-access datasets from Roboflow automatically.

You need a FREE Roboflow account to get an API key:
  1. Go to https://roboflow.com and sign up (free)
  2. Go to https://app.roboflow.com/settings/api
  3. Copy your API key
  4. Run: python scripts/download_datasets.py --api_key YOUR_KEY_HERE

Usage:
    python scripts/download_datasets.py --api_key YOUR_KEY_HERE
"""

import argparse
from pathlib import Path

def download_all(api_key):
    try:
        from roboflow import Roboflow
    except ImportError:
        print("Installing roboflow...")
        import subprocess
        subprocess.run(["pip", "install", "roboflow"], check=True)
        from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    Path("dataset").mkdir(exist_ok=True)

    print("\n📥 Downloading Construction & Demolition Waste dataset...")
    try:
        project = rf.workspace("garbage-xkjh5").project("construction-and-demolition-waste-object-detection")
        dataset = project.version(1).download("yolov8", location="dataset/construction_waste")
        print("  ✅ Done")
    except Exception as e:
        print(f"  ⚠️  Could not auto-download: {e}")
        print("  Manual: https://universe.roboflow.com/garbage-xkjh5/construction-and-demolition-waste-object-detection")

    print("\n📥 Downloading Garbage on Road dataset...")
    try:
        project = rf.workspace("material-identification").project("garbage-classification-3")
        dataset = project.version(2).download("yolov8", location="dataset/garbage_road")
        print("  ✅ Done")
    except Exception as e:
        print(f"  ⚠️  Could not auto-download: {e}")
        print("  Manual: https://universe.roboflow.com/browse?q=garbage+on+road&t=object-detection")

    print("\n📥 Downloading Overflowing Dustbin dataset...")
    try:
        project = rf.workspace("thesis-kh7mh").project("garbage-overflow")
        dataset = project.version(1).download("yolov8", location="dataset/overflowing_dustbin")
        print("  ✅ Done")
    except Exception as e:
        print(f"  ⚠️  Could not auto-download: {e}")
        print("  Manual: https://universe.roboflow.com/browse?q=overflowing+dustbin&t=object-detection")

    print("\n✅ Dataset download complete!")
    print("Next: python scripts/train_all.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api_key", required=True, help="Your Roboflow API key")
    args = parser.parse_args()
    download_all(args.api_key)
