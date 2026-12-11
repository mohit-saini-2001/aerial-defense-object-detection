"""Dual-Architecture Aerial Object Detection Trainer (YOLO vs. Vision Transformer RT-DETR).

Trains and benchmarks two fundamentally different detection paradigms on the
exact same aerial dataset split:
    1. CNN-based One-Stage Detector: Ultralytics YOLO (e.g., `yolo11n.pt`)
    2. Vision Transformer Detector:  Baidu RT-DETR (`rtdetr-l.pt`) — anchor-free,
       NMS-free hybrid transformer encoder with IoU-aware query selection.

Logs a unified quantitative comparison (`mAP@0.5`, `mAP@0.5:0.95`, `Precision`,
`Recall`, `Inference ms/frame`, `FPS`) to `outputs/model_benchmark.csv`, and
exports the best-performing YOLO/RT-DETR checkpoint to ONNX for edge deployment.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from ultralytics import RTDETR, YOLO


def extract_metrics(model_label: str, val_results) -> Dict:
    """Parse Ultralytics validation object into a flat dictionary for CSV logging."""
    box = val_results.box
    speed = val_results.speed  # dict with 'preprocess', 'inference', 'postprocess' (ms)
    infer_ms = float(speed.get("inference", 0.0))
    total_ms = float(
        speed.get("preprocess", 0.0)
        + speed.get("inference", 0.0)
        + speed.get("postprocess", 0.0)
    )
    fps = 1000.0 / max(total_ms, 1e-3)

    return {
        "model": model_label,
        "mAP50": round(float(box.map50), 4),
        "mAP50_95": round(float(box.map), 4),
        "precision": round(float(box.mp), 4),
        "recall": round(float(box.mr), 4),
        "inference_ms": round(infer_ms, 2),
        "total_ms": round(total_ms, 2),
        "fps": round(fps, 2),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train & benchmark YOLO vs. Vision Transformer (RT-DETR) on aerial imagery."
    )
    parser.add_argument("--data", type=str, required=True, help="Path to dataset.yaml.")
    parser.add_argument("--yolo_weights", type=str, default="yolo11n.pt", help="Pretrained YOLO weights.")
    parser.add_argument("--rtdetr_weights", type=str, default="rtdetr-l.pt", help="Pretrained RT-DETR weights.")
    parser.add_argument("--epochs", type=int, default=15, help="Training epochs per architecture.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image resolution (px).")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (auto-reduced for RT-DETR if needed).")
    parser.add_argument("--project", type=str, default="outputs/runs", help="Directory for training runs.")
    parser.add_argument("--export_onnx", action="store_true", help="Export trained models to ONNX format.")
    parser.add_argument("--skip_rtdetr", action="store_true", help="Only train YOLO (useful on CPU).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = 0 if torch.cuda.is_available() else "cpu"
    project_dir = Path(args.project).resolve().resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    benchmark_rows: List[Dict] = []

    # ------------------------------------------------------------------
    # 1. Train & Validate CNN Baseline (Ultralytics YOLO)
    # ------------------------------------------------------------------
    print(f"\n[1/2] Fine-tuning YOLO ({args.yolo_weights}) on {args.data}...")
    yolo_model = YOLO(args.yolo_weights)
    yolo_model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(project_dir),
        name="yolo_aerial",
        exist_ok=True,
        # Aerial-friendly augmentations (mosaic + mild HSV/lighting jitter for night robustness)
        mosaic=1.0,
        hsv_v=0.4,
        fliplr=0.5,
        verbose=True,
    )

    yolo_best_path = Path(yolo_model.trainer.save_dir) / "weights" / "best.pt"
    yolo_best = YOLO(str(yolo_best_path))
    yolo_val = yolo_best.val(data=args.data, imgsz=args.imgsz, device=device)
    benchmark_rows.append(extract_metrics(f"YOLO ({args.yolo_weights})", yolo_val))

    if args.export_onnx:
        print("[Export] Exporting best YOLO model to ONNX...")
        yolo_best.export(format="onnx", imgsz=args.imgsz, simplify=True)

    # ------------------------------------------------------------------
    # 2. Train & Validate Vision Transformer (Baidu RT-DETR)
    # ------------------------------------------------------------------
    if not args.skip_rtdetr:
        print(f"\n[2/2] Fine-tuning Vision Transformer RT-DETR ({args.rtdetr_weights}) on {args.data}...")
        rtdetr_model = RTDETR(args.rtdetr_weights)
        # Use smaller batch size for RT-DETR-L to fit comfortably in 16GB T4 VRAM
        rtdetr_batch = min(args.batch, 8)
        rtdetr_model.train(
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=rtdetr_batch,
            device=device,
            project=str(project_dir),
            name="rtdetr_aerial",
            exist_ok=True,
            # Required for PyTorch 2.x CUDA deformable attention (F.grid_sample)
            deterministic=False,
            hsv_v=0.4,
            fliplr=0.5,
            verbose=True,
        )

        rtdetr_best_path = Path(rtdetr_model.trainer.save_dir) / "weights" / "best.pt"
        rtdetr_best = RTDETR(str(rtdetr_best_path))
        rtdetr_val = rtdetr_best.val(data=args.data, imgsz=args.imgsz, device=device)
        benchmark_rows.append(extract_metrics(f"Vision Transformer ({args.rtdetr_weights})", rtdetr_val))

        if args.export_onnx:
            print("[Export] Exporting best RT-DETR model to ONNX...")
            rtdetr_best.export(format="onnx", imgsz=args.imgsz, simplify=True)

    # ------------------------------------------------------------------
    # 3. Export Unified Quantitative Benchmark Table
    # ------------------------------------------------------------------
    df = pd.DataFrame(benchmark_rows)
    out_csv = Path("outputs/model_benchmark.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    print("\n=== Aerial Object Detection Benchmark (YOLO vs. Vision Transformer) ===")
    print(df.to_string(index=False))
    print(f"\nSaved benchmark report to: {out_csv}")


if __name__ == "__main__":
    main()
