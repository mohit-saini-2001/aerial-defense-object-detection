# Aerial & Drone Object Detection (YOLO vs. Vision Transformer RT-DETR + SAHI)

An end-to-end computer vision object detection pipeline tailored for UAV and defense aerial surveillance. This repository covers the full production workflow—**data annotation QA & YOLO/COCO conversion**, **dual-architecture training (CNN-based YOLO vs. Vision Transformer RT-DETR)**, **SAHI tiled inference for distant small targets**, and **ONNX edge export**.

---

## Key Engineering Highlights

* **Data Annotation Auditing & Format Interoperability (`src/annotation_utils.py`):**
  * Automated QA scanner flagging missing/empty labels, out-of-bounds boxes, degenerate zero-area annotations, class imbalance, and small-target ratios (`< 32x32 px`).
  * Bidirectional **YOLO `.txt` <-> COCO `.json`** converters with automatic boundary clipping for clean CVAT / Roboflow workflows.
* **Dual-Architecture Training & Benchmarking (`train_compare.py`):**
  * Fine-tunes **Ultralytics YOLO (`yolo11n`)** and **Vision Transformer `RT-DETR-L`** (anchor-free, NMS-free hybrid transformer encoder) on the exact same aerial split.
  * Logs `mAP@0.5`, `mAP@0.5:0.95`, `Precision`, `Recall`, and hardware latency (`ms/frame`, `FPS`), and exports production weights to **ONNX**.
* **Small-Target Recovery with SAHI (`sahi_inference.py`):**
  * Wraps trained detectors with **Slicing Aided Hyper Inference (SAHI)** to tile high-resolution aerial frames into overlapping `512x512` patches, recovering tiny distant vehicles/drones lost during standard resizing.

---

## Repository Structure

```text
aerial-defense-object-detection/
├── train_compare.py                     # Unified YOLO vs. Vision Transformer (RT-DETR) trainer
├── sahi_inference.py                    # Standard vs. SAHI tiled small-target inference & ablation
├── requirements.txt                     # Python dependencies
├── src/
│   └── annotation_utils.py              # Dataset QA audit & YOLO <-> COCO converters
├── scripts/
│   └── prepare_dataset.py               # Prepares VisDrone aerial subset (or synthetic test split) + QA
└── notebooks/
    └── Aerial_Detection_Colab.ipynb     # Ready-to-run Google Colab T4 training & SAHI notebook
```

---

## Benchmark Summary (Populate After Running on Colab T4 GPU)

### 1. CNN (YOLO) vs. Vision Transformer (RT-DETR) on Aerial Validation Split

| Model Architecture | Backbone Paradigm | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Latency (ms/frame) | FPS (T4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv11n** | CNN (One-Stage) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| **RT-DETR-L** | Vision Transformer (NMS-Free) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### 2. Small-Target Recovery Ablation (Standard vs. SAHI Tiled Inference)

*(Add your generated `outputs/sahi_comparisons/*_sahi_compare.png` visuals and recovery table here after running the Colab notebook.)*

---

## Quick Start

### 1. Install Dependencies
```bash
git clone https://github.com/mohit-saini-2001/aerial-defense-object-detection.git
cd aerial-defense-object-detection
pip install -r requirements.txt
```

### 2. Prepare VisDrone Aerial Subset & Run Annotation QA Audit
```bash
python scripts/prepare_dataset.py --mode visdrone --out_dir data/aerial_subset --num_train 400 --num_val 100
```

### 3. Train & Benchmark YOLO vs. Vision Transformer (RT-DETR) + Export ONNX
```bash
python train_compare.py   --data data/aerial_subset/dataset.yaml   --yolo_weights yolo11n.pt   --rtdetr_weights rtdetr-l.pt   --epochs 15   --imgsz 640   --export_onnx
```

### 4. Run SAHI Small-Target Tiled Inference Comparison
```bash
python sahi_inference.py   --weights outputs/runs/yolo_aerial/weights/best.pt   --model_type ultralytics   --source data/aerial_subset/images/val   --slice_size 512   --overlap 0.20   --max_images 4
```

---

## Acknowledgments & Open-Source Attribution

* Detection training, Vision Transformer (`RT-DETR`), and ONNX export pipelines are powered by **[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)**.
* Tiled small-object inference is powered by **[obss/SAHI](https://github.com/obss/sahi)**.
