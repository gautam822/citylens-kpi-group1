"""
evaluate.py
-----------
Evaluates all 3 trained models and generates a final report
with weighted accuracy score for submission.

Usage:
    python scripts/evaluate.py
"""

import json
from pathlib import Path
from ultralytics import YOLO
import pandas as pd

MODELS = [
    {
        "name": "construction_waste",
        "weights": "runs/train/construction_waste/weights/best.pt",
        "config": "configs/construction_waste.yaml",
        "weight": 0.50,
        "description": "Construction & Demolition Waste Dumping",
    },
    {
        "name": "garbage_road",
        "weights": "runs/train/garbage_road/weights/best.pt",
        "config": "configs/garbage_road.yaml",
        "weight": 0.30,
        "description": "Garbage on Road",
    },
    {
        "name": "overflowing_dustbin",
        "weights": "runs/train/overflowing_dustbin/weights/best.pt",
        "config": "configs/overflowing_dustbin.yaml",
        "weight": 0.20,
        "description": "Overflowing Dustbins",
    },
]


def evaluate_model(cfg):
    """Run validation and return metrics."""
    weights = cfg["weights"]
    if not Path(weights).exists():
        print(f"  ⚠️  Weights not found: {weights}")
        print(f"      Train first: python scripts/train_all.py")
        return None

    model = YOLO(weights)
    metrics = model.val(data=cfg["config"], imgsz=640, verbose=False)

    return {
        "name": cfg["name"],
        "description": cfg["description"],
        "weight": cfg["weight"],
        "mAP50": metrics.box.map50,
        "mAP50_95": metrics.box.map,
        "precision": metrics.box.mp,
        "recall": metrics.box.mr,
    }


def main():
    results = []
    print("\nEvaluating all models...\n")

    for cfg in MODELS:
        print(f"Evaluating: {cfg['description']}")
        r = evaluate_model(cfg)
        if r:
            results.append(r)

    if not results:
        print("No models evaluated. Please train first.")
        return

    # Print report
    print("\n" + "="*70)
    print("EVALUATION REPORT — CityLens KPI Group 1")
    print("="*70)

    df = pd.DataFrame(results)
    df["weighted_mAP50"] = df["mAP50"] * df["weight"]

    for _, row in df.iterrows():
        status = "✅ PASS" if row["mAP50"] >= 0.85 else "❌ FAIL (need >85%)"
        print(f"\n  {row['description']}")
        print(f"    mAP@50:      {row['mAP50']:.4f}  {status}")
        print(f"    mAP@50-95:   {row['mAP50_95']:.4f}")
        print(f"    Precision:   {row['precision']:.4f}")
        print(f"    Recall:      {row['recall']:.4f}")
        print(f"    Weight:      {row['weight']*100:.0f}%")

    total = df["weighted_mAP50"].sum()
    final = "✅ PRIZE ELIGIBLE" if total >= 0.85 else "⚠️  NEEDS IMPROVEMENT"
    print(f"\n  Weighted mAP50 Score: {total:.4f}  →  {final}")
    print("="*70)

    # Save report
    Path("results").mkdir(exist_ok=True)
    report = df.to_dict(orient="records")
    report.append({"weighted_total_mAP50": total})
    with open("results/evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nReport saved to: results/evaluation_report.json")


if __name__ == "__main__":
    main()
