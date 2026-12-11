"""Small-Target Aerial Inference: Standard vs. SAHI Slicing Aided Hyper Inference.

High-altitude UAV cameras capture wide fields of view where distant drones,
vehicles, or personnel occupy only 15-30 pixels. Resizing a full 1080p/4K frame
down to 640x640 destroys these tiny targets.

This script runs both:
    1. Standard Full-Frame Inference
    2. SAHI Sliced/Tiled Inference (overlapping 512x512 patches stitched via NMS/NMM)

and outputs side-by-side visual comparisons plus a CSV quantifying the exact
number of additional small targets recovered by SAHI and the latency trade-off.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pandas as pd
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_prediction, get_sliced_prediction

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def draw_sahi_predictions(
    bgr_image: np.ndarray,
    object_predictions,
    box_color: tuple = (50, 220, 120),
) -> np.ndarray:
    """Render clean bounding boxes and class/confidence tags on a copy of the frame."""
    canvas = bgr_image.copy()
    for pred in object_predictions:
        x1, y1, x2, y2 = map(int, pred.bbox.to_xyxy())
        label = f"{pred.category.name} {pred.score.value:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(
            canvas,
            label,
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            box_color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def add_header_banner(image: np.ndarray, title: str, subtitle: str) -> np.ndarray:
    """Attach a dark comparison header banner above an annotated frame."""
    _, w = image.shape[:2]
    banner = np.full((46, w, 3), (20, 24, 30), dtype=np.uint8)
    cv2.putText(banner, title, (12, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 252), 1, cv2.LINE_AA)
    cv2.putText(banner, subtitle, (12, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (130, 225, 175), 1, cv2.LINE_AA)
    return np.vstack([banner, image])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Standard vs. SAHI Tiled Inference on aerial images.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained `.pt` weights.")
    parser.add_argument(
        "--model_type",
        type=str,
        default="ultralytics",
        choices=["ultralytics", "rtdetr"],
        help="SAHI loader type ('ultralytics' for YOLO, 'rtdetr' for RT-DETR).",
    )
    parser.add_argument("--source", type=str, required=True, help="Input image file or directory.")
    parser.add_argument("--output", type=str, default="outputs/sahi_comparisons", help="Output folder.")
    parser.add_argument("--conf", type=float, default=0.30, help="Detection confidence threshold.")
    parser.add_argument("--slice_size", type=int, default=512, help="Tile width & height in pixels.")
    parser.add_argument("--overlap", type=float, default=0.20, help="Tile overlap ratio (0.0 - 0.5).")
    parser.add_argument("--max_images", type=int, default=6, help="Max images to process from a directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    detection_model = AutoDetectionModel.from_pretrained(
        model_type=args.model_type,
        model_path=args.weights,
        confidence_threshold=args.conf,
        device=device,
    )

    src_path = Path(args.source)
    if src_path.is_file():
        image_files: List[Path] = [src_path]
    else:
        image_files = sorted(
            [p for p in src_path.iterdir() if p.suffix.lower() in SUPPORTED_EXTS]
        )[: args.max_images]

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for img_path in image_files:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        # 1. Standard full-frame inference
        t0 = time.perf_counter()
        std_res = get_prediction(str(img_path), detection_model)
        std_ms = (time.perf_counter() - t0) * 1000.0
        std_count = len(std_res.object_prediction_list)

        # 2. SAHI sliced/tiled inference for tiny distant targets
        t1 = time.perf_counter()
        sahi_res = get_sliced_prediction(
            str(img_path),
            detection_model,
            slice_height=args.slice_size,
            slice_width=args.slice_size,
            overlap_height_ratio=args.overlap,
            overlap_width_ratio=args.overlap,
            verbose=0,
        )
        sahi_ms = (time.perf_counter() - t1) * 1000.0
        sahi_count = len(sahi_res.object_prediction_list)

        # Render side-by-side comparison visual
        std_vis = draw_sahi_predictions(bgr, std_res.object_prediction_list, box_color=(70, 175, 255))
        sahi_vis = draw_sahi_predictions(bgr, sahi_res.object_prediction_list, box_color=(60, 230, 130))

        left = add_header_banner(
            std_vis,
            "Standard Full-Frame Inference",
            f"Detections: {std_count} | Latency: {std_ms:.1f} ms",
        )
        right = add_header_banner(
            sahi_vis,
            f"SAHI Tiled Inference ({args.slice_size}px, {int(args.overlap*100)}% overlap)",
            f"Detections: {sahi_count} (+{sahi_count - std_count}) | Latency: {sahi_ms:.1f} ms",
        )
        divider = np.full((left.shape[0], 6, 3), (45, 52, 62), dtype=np.uint8)
        combined = np.hstack([left, divider, right])
        cv2.imwrite(str(out_dir / f"{img_path.stem}_sahi_compare.png"), combined)

        rows.append(
            {
                "image": img_path.name,
                "standard_detections": std_count,
                "sahi_detections": sahi_count,
                "recovered_small_targets": sahi_count - std_count,
                "standard_ms": round(std_ms, 1),
                "sahi_ms": round(sahi_ms, 1),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "sahi_ablation.csv"
    df.to_csv(csv_path, index=False)
    print("\n=== Standard vs. SAHI Small-Target Recovery Summary ===")
    print(df.to_string(index=False))
    print(f"\nSaved SAHI comparisons to: {out_dir}")


if __name__ == "__main__":
    main()
