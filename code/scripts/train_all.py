"""
train_all.py - Trains all 3 YOLOv8 models for CityLens KPI Group 1
Usage:
    python scripts/train_all.py --device cpu
    python scripts/train_all.py --device 0   (if GPU available)
"""

import argparse
import time
from pathlib import Path
from ultralytics import YOLO

MODELS = [
    {
        "name": "construction_waste",
        "config": "dataset/construction_waste/data.yaml",
        "weight": 0.50,
        "description": "Construction & Demolition Waste Dumping"
    },
    {
        "name": "garbage_road",
        "config": "dataset/garbage_road/data.yaml",
        "weight": 0.30,
        "description": "Garbage on Road"
    },
    {
        "name": "overflowing_dustbin",
        "config": "dataset/overflowing_dustbin/data.yaml",
        "weight": 0.20,
        "description": "Overflowing Dustbins"
    },
]


def train_model(model_cfg, base_model, epochs, imgsz, device):
    name = model_cfg["name"]
    config = model_cfg["config"]

    if not Path(config).exists():
        print(f"\n  ⚠️  Skipping {name} — config not found: {config}")
        return None

    print(f"\n{'='*60}")
    print(f"Training: {model_cfg['description']}")
    print(f"Config:   {config}")
    print(f"Weight:   {model_cfg['weight']*100:.0f}%")
    print(f"{'='*60}")

    model = YOLO(base_model)
    results = model.train(
        data=config,
        epochs=epochs,
        imgsz=imgsz,
        device=device,
        project="runs/train",
        name=name,
        exist_ok=True,
        patience=15,
        batch=8,
        workers=2,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=1.0,
        save=True,
        plots=True,
        val=True,
        verbose=True,
    )
    return results


def main(args):
    start = time.time()
    all_results = []

    for model_cfg in MODELS:
        results = train_model(
            model_cfg=model_cfg,
            base_model=args.model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            device=args.device,
        )
        if results:
            all_results.append((results, model_cfg))

    # Summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE — SUMMARY")
    print("="*60)
    total_score = 0
    for res, cfg in all_results:
        try:
            map50 = res.results_dict.get("metrics/mAP50(B)", 0)
        except:
            map50 = 0
        weighted = map50 * cfg["weight"]
        total_score += weighted
        status = "✅ PASS" if map50 >= 0.85 else "❌ BELOW 85%"
        print(f"  {cfg['description']:<40} mAP50: {map50:.3f}  {status}")

    print(f"\n  Weighted Score: {total_score:.3f}")
    print(f"\nWeights saved to:")
    for cfg in MODELS:
        print(f"  runs/train/{cfg['name']}/weights/best.pt")
    elapsed = time.time() - start
    print(f"\nTotal time: {elapsed/3600:.1f} hours")
    print("\nNext: python scripts/infer.py --input C:/Users/Dell/Downloads/images --output results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    main(args)
