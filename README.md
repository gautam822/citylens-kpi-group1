# CityLens AI Hackathon 2026 — KPI Group 1: Cleanliness & Waste Management

## Team Submission

---

## 1. Problem Statement
Detect cleanliness and waste management issues from CCTV footage across Gurugram with minimum 85% accuracy.

### Categories:
| Priority | Category | Weightage |
|---|---|---|
| 1 | Construction & Demolition Waste Dumping | 50% |
| 2 | Garbage on Road | 30% |
| 3 | Overflowing Dustbins | 20% |

---

## 2. Model Architecture

### Framework: YOLOv8s (You Only Look Once - version 8, Small)
- **Base Model:** YOLOv8s pretrained on COCO dataset
- **Input Size:** 640x640 pixels
- **Training:** 50 epochs with early stopping (patience=15)
- **Optimizer:** AdamW (lr=0.001)
- **Augmentation:** Mosaic, MixUp, HSV, Horizontal Flip, Copy-Paste

### Why YOLOv8?
- Real-time detection suitable for CCTV footage
- State-of-the-art accuracy for object detection
- Lightweight enough for deployment on edge devices
- Open-source and free to use

### Model Details:
| Model | Classes | Training Images | Architecture |
|---|---|---|---|
| construction_waste | construction_waste | 8,179 | YOLOv8s |
| garbage_road | garbage | 13,000+ | YOLOv8s |
| overflowing_dustbin | overflowing_dustbin | 800+ | YOLOv8s |

---

## 3. Datasets Used

### Open-Access Datasets:
| Dataset | Source | Images | License |
|---|---|---|---|
| Construction and Demolition Waste | Roboflow Universe | 183 | CC BY 4.0 |
| Stacked Construction Solid Waste | Kaggle (bazenr) | 8,179 | Open |
| Garbage Classification v2 | Kaggle (sumn2u) | 13,000+ | Open |
| Garbage Overflow | Kaggle (bhanu77) | 800+ | Open |
| Waste Bin Fill Level | Roboflow Universe | 460 | CC BY 4.0 |

### CCTV Dataset:
- Gurugram CCTV footage provided by organizers via `sftp://samar.iitk.ac.in`
- Locations include: Bristol Chowk, Acme Chowk, Khushbu Chowk, Wazirabad Village

---

## 4. Performance Metrics

### Training Results:
| Model | mAP50 | Precision | Recall |
|---|---|---|---|
| Construction Waste | 0.979 | 0.977 | 0.994 |
| Garbage Road | 0.995 | 0.994 | 0.995 |
| Overflowing Dustbin | 0.992 | 0.994 | 0.995 |

### Inference on Gurugram CCTV:
- Total images processed: 3,026
- Total detections: 9,079
- Average confidence: 92%

---

## 5. Output Format

### Bounding Box Output (per frame):
```
filename, model, class, confidence, x_center, y_center, width, height, x1, y1, x2, y2
```

### Example:
```
Bristol_Chowk_19h_09m_30s.jpg, construction_waste, construction_waste, 0.9433, 1282.5, 957.0, 2555, 1914, 5, 0, 2560, 1914
```

---

## 6. Project Structure
```
submission/
├── README.md                          ← This file
├── code/
│   ├── scripts/
│   │   ├── train_all.py               ← Train all 3 models
│   │   ├── infer.py                   ← Run inference on images
│   │   ├── evaluate.py                ← Evaluate model accuracy
│   │   ├── prepare_dataset.py         ← Prepare datasets
│   │   └── download_datasets.py       ← Download Roboflow datasets
│   ├── configs/
│   │   ├── construction_waste.yaml    ← Dataset config
│   │   ├── garbage_road.yaml          ← Dataset config
│   │   └── overflowing_dustbin.yaml   ← Dataset config
│   └── kaggle_notebook.ipynb          ← Full training notebook (Kaggle)
├── results/
│   └── bounding_boxes.csv             ← All detections on Gurugram CCTV
└── docs/
    └── external_references.md         ← All datasets and references
```

---

## 7. How to Run

### Prerequisites:
```bash
pip install ultralytics opencv-python pandas matplotlib roboflow
```

### Step 1 — Download Datasets:
```bash
python code/scripts/download_datasets.py --api_key YOUR_ROBOFLOW_KEY
```

### Step 2 — Train Models:
```bash
python code/scripts/train_all.py --device cpu
# OR with GPU:
python code/scripts/train_all.py --device 0
```

### Step 3 — Run Inference:
```bash
python code/scripts/infer.py --input path/to/images --output results/
```

### Step 4 — Evaluate:
```bash
python code/scripts/evaluate.py
```

---

## 8. External References & Tools Used
- YOLOv8: https://github.com/ultralytics/ultralytics
- Roboflow: https://roboflow.com
- Kaggle Datasets: https://kaggle.com
- OpenCV: https://opencv.org
- PyTorch: https://pytorch.org


