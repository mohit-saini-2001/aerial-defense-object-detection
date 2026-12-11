# Aerial & Drone Object Detection (YOLO vs. Vision Transformer RT-DETR + SAHI)

An end-to-end computer vision object detection pipeline tailored for UAV and defense aerial surveillance. This repository covers the full production workflow—**data annotation QA & YOLO/COCO conversion**, **dual-architecture training (CNN-based YOLO vs. Vision Transformer RT-DETR)**, **SAHI tiled inference for distant small targets**, and **ONNX edge export**—benchmarked on an NVIDIA Tesla T4 GPU.

---

## Key Engineering Highlights

* **Data Annotation Auditing & Format Interoperability (`src/annotation_utils.py`):**
  * Automated QA scanner flagging missing/empty labels, out-of-bounds boxes, degenerate zero-area annotations, class imbalance, and small-target ratios (`< 32x32 px`).
  * Bidirectional **YOLO `.txt` <-> COCO `.json`** converters with automatic boundary clipping for clean CVAT / Roboflow workflows.
* **Dual-Architecture Training & Benchmarking (`train_compare.py`):**
  * Fine-tunes **Ultralytics YOLO (`yolo11n`)** and **Vision Transformer `RT-DETR-L`** (anchor-free, NMS-free hybrid transformer encoder) on the exact same VisDrone aerial split (400 train / 100 val, 15 epochs).
  * Logs `mAP@0.5`, `mAP@0.5:0.95`, `Precision`, `Recall`, and hardware latency (`ms/frame`, `FPS`), and exports production weights to **ONNX**.
* **Small-Target Recovery with SAHI (`sahi_inference.py`):**
  * Wraps trained detectors with **Slicing Aided Hyper Inference (SAHI)** to tile high-resolution aerial frames into overlapping `512x512` patches, recovering tiny distant vehicles and personnel lost during standard resizing.

---

## Repository Structure

```text
aerial-defense-object-detection/
├── train_compare.py                     # Unified YOLO vs. Vision Transformer (RT-DETR) trainer
├── sahi_inference.py                    # Standard vs. SAHI tiled small-target inference & ablation
├── requirements.txt                     # Python dependencies
├── assets/                              # SAHI small-target visual comparison grids
├── src/
│   └── annotation_utils.py              # Dataset QA audit & YOLO <-> COCO converters
├── scripts/
│   └── prepare_dataset.py               # Prepares VisDrone aerial subset + QA audit + COCO export
└── notebooks/
    └── Aerial_Detection_Colab.ipynb     # Ready-to-run Google Colab T4 training & SAHI notebook
```

---

## Benchmark Results (VisDrone Aerial Split, NVIDIA Tesla T4 GPU)

### 1. CNN (YOLOv11n) vs. Vision Transformer (RT-DETR-L)

| Model Architecture | Backbone Paradigm | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Inference (ms) | Total (ms) | FPS (T4) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv11n** | CNN (One-Stage) | 0.1612 | 0.0896 | 0.2699 | 0.2090 | **4.19** | **8.67** | **115.31** |
| **RT-DETR-L** | Vision Transformer (NMS-Free) | **0.2876** | **0.1658** | **0.5474** | **0.3089** | 38.18 | 42.75 | 23.39 |

**Key Engineering Takeaway:**
* **Accuracy vs. Edge Latency Trade-Off:** The Vision Transformer (`RT-DETR-L`) achieves a **+78.4% relative gain in mAP@0.5** and **2.0x higher precision** in dense aerial scenes due to global self-attention and NMS-free bipartite matching, while maintaining real-time throughput (**23.4 FPS**). Meanwhile, **YOLOv11n** runs **4.9x faster (115.3 FPS)**, making it ideal for strictly power-constrained onboard UAV hardware.

### 2. Small-Target Recovery Ablation (Standard vs. SAHI Tiled Inference)

| Aerial Validation Frame | Standard Detections | SAHI Detections (`512px`, `20%` overlap) | Recovered Small Targets | Standard Latency (ms) | SAHI Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0000001_03999_d_0000007.jpg` | 11 | **29** | **+18 (+163.6%)** | 2,646.2 *(warmup)* | 328.5 |
| `0000001_05249_d_0000009.jpg` | 63 | **99** | **+36 (+57.1%)** | 45.5 | 277.9 |
| `0000021_00500_d_0000002.jpg` | 6 | 6 | +0 | 20.2 |
