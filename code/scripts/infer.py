"""
infer.py
--------
Runs all 3 models on input images/videos and:
  - Draws bounding boxes on output frames
  - Saves bounding box coordinates (x, y, width, height) per frame
  - Generates a CSV summary for submission

Usage:
    # Single image
    python scripts/infer.py --input path/to/image.jpg

    # Folder of images
    python scripts/infer.py --input path/to/folder/

    # Video file
    python scripts/infer.py --input path/to/video.mp4

    # Use your CCTV dataset
    python scripts/infer.py --input "C:/Users/Dell/Downloads/images"
"""

import argparse
import cv2
import json
import csv
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime

# ── MODEL CONFIG ──────────────────────────────────────────────────────────────
MODELS = [
    {
        "name": "construction_waste",
        "weights": "runs/train/construction_waste/weights/best.pt",
        "classes": ["small_debris", "large_debris"],
        "color": (0, 165, 255),   # Orange
        "weight": 0.50,
    },
    {
        "name": "garbage_road",
        "weights": "runs/train/garbage_road/weights/best.pt",
        "classes": ["household_waste", "industrial_waste", "organic_waste",
                    "bottles_containers", "discarded_furniture"],
        "color": (0, 0, 255),     # Red
        "weight": 0.30,
    },
    {
        "name": "overflowing_dustbin",
        "weights": "runs/train/overflowing_dustbin/weights/best.pt",
        "classes": ["unattended_trash_bags", "overflowing_bin"],
        "color": (255, 0, 0),     # Blue
        "weight": 0.20,
    },
]

CONF_THRESHOLD = 0.25   # Minimum confidence to show detection


def load_models():
    """Load all trained models."""
    loaded = []
    for cfg in MODELS:
        p = Path(cfg["weights"])
        if not p.exists():
            print(f"  ⚠️  Weights not found: {p}  (train first)")
            continue
        model = YOLO(cfg["weights"])
        loaded.append({**cfg, "model": model})
        print(f"  ✅ Loaded: {cfg['name']}")
    return loaded


def run_inference_on_image(image_path, models, out_dir, csv_writer):
    """Run all models on a single image, draw boxes, save results."""
    img = cv2.imread(str(image_path))
    if img is None:
        return

    filename = Path(image_path).name
    all_detections = []

    for m in models:
        results = m["model"](img, conf=CONF_THRESHOLD, verbose=False)[0]
        boxes = results.boxes

        if boxes is None or len(boxes) == 0:
            continue

        for box in boxes:
            # Get coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x_center = (x1 + x2) / 2
            y_center = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = m["classes"][cls_id] if cls_id < len(m["classes"]) else f"class_{cls_id}"

            # Draw bounding box
            color = m["color"]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            label = f"{cls_name} {conf:.2f}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - lh - 4), (x1 + lw, y1), color, -1)
            cv2.putText(img, label, (x1, y1 - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            detection = {
                "filename": filename,
                "model": m["name"],
                "class": cls_name,
                "confidence": round(conf, 4),
                "x": round(x_center, 2),
                "y": round(y_center, 2),
                "width": w,
                "height": h,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            }
            all_detections.append(detection)

            # Write to CSV
            csv_writer.writerow([
                filename, m["name"], cls_name,
                round(conf, 4),
                round(x_center, 2), round(y_center, 2), w, h,
                x1, y1, x2, y2
            ])

    # Save output image with boxes
    out_path = out_dir / f"detected_{filename}"
    cv2.imwrite(str(out_path), img)

    return all_detections


def main(args):
    input_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\nLoading models...")
    models = load_models()
    if not models:
        print("No models loaded. Please train first: python scripts/train_all.py")
        return

    # Collect input files
    if input_path.is_dir():
        files = list(input_path.rglob("*.jpg")) + \
                list(input_path.rglob("*.jpeg")) + \
                list(input_path.rglob("*.png"))
    else:
        files = [input_path]

    print(f"\nRunning inference on {len(files)} image(s)...")

    # Open CSV for bounding box coordinates
    csv_path = out_dir / "bounding_boxes.csv"
    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "filename", "model", "class", "confidence",
            "x_center", "y_center", "width", "height",
            "x1", "y1", "x2", "y2"
        ])

        total_detections = 0
        for i, f in enumerate(files):
            dets = run_inference_on_image(f, models, out_dir, writer)
            if dets:
                total_detections += len(dets)
            if (i + 1) % 50 == 0:
                print(f"  Processed {i+1}/{len(files)} images...")

    print(f"\n✅ Done!")
    print(f"   Images with boxes: {out_dir}/")
    print(f"   Bounding box CSV:  {csv_path}")
    print(f"   Total detections:  {total_detections}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run CityLens inference")
    parser.add_argument("--input", type=str, required=True,
                        help="Input image, folder, or video path")
    parser.add_argument("--output", type=str, default="results",
                        help="Output folder for results")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold")
    args = parser.parse_args()
    main(args)
