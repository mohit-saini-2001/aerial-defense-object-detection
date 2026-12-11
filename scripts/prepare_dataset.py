"""Aerial Surveillance Dataset Preparation & Annotation QA Script.

Supports two workflows:
    1. `--mode visdrone`: Downloads the official VisDrone-DET aerial UAV dataset
       via Ultralytics and builds a clean, fast-training stratified subset
       (e.g., 400 train / 100 val images) so you can train and compare both
       YOLO and Vision Transformer (RT-DETR) on a free Colab T4 GPU in minutes.
    2. `--mode synthetic`: Generates a lightweight synthetic aerial airfield
       YOLO dataset locally (zero internet required) for instant pipeline
       verification and unit testing.

In both modes, the script runs `audit_yolo_dataset` and exports a COCO `.json`
copy of the validation annotations to demonstrate full YOLO <-> COCO annotation
interoperability.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

# Allow running directly via `python scripts/prepare_dataset.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.annotation_utils import audit_yolo_dataset, yolo_to_coco


def _write_dataset_yaml(yaml_path: Path, root_dir: Path, class_names: Dict[int, str]) -> None:
    """Write a clean Ultralytics-compatible dataset.yaml file."""
    lines = [
        f"path: {root_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for cid, name in sorted(class_names.items()):
        lines.append(f"  {cid}: {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


VISDRONE_CLASSES: Dict[int, str] = {
    0: "pedestrian",
    1: "people",
    2: "bicycle",
    3: "car",
    4: "van",
    5: "truck",
    6: "tricycle",
    7: "awning-tricycle",
    8: "bus",
    9: "motor",
}

SYNTHETIC_CLASSES: Dict[int, str] = {
    0: "drone",
    1: "military_vehicle",
    2: "aircraft",
}


def generate_synthetic_yolo_dataset(
    out_dir: Path,
    num_train: int = 30,
    num_val: int = 10,
    img_size: int = 640,
) -> Path:
    """Create a synthetic aerial surveillance dataset in standard YOLO format."""
    rng = np.random.default_rng(42)

    for split, count in [("train", num_train), ("val", num_val)]:
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for idx in range(count):
            # Olive/slate aerial terrain backdrop
            bg = rng.integers(50, 95, size=(img_size, img_size, 3), dtype=np.uint8)
            bg[:, :, 1] = np.clip(bg[:, :, 1] + 20, 0, 255)
            frame = cv2.GaussianBlur(bg, (7, 7), 0)

            # Draw faint runway / road lines
            cv2.line(frame, (0, img_size // 2), (img_size, img_size // 2), (100, 102, 105), 24)

            label_lines: List[str] = []
            num_objs = int(rng.integers(3, 8))
            for _ in range(num_objs):
                cls_id = int(rng.integers(0, 3))
                # Deliberately include tiny targets (14-28 px) for SAHI testing
                bw = int(rng.integers(16, 48))
                bh = int(rng.integers(14, 38))
                x1 = int(rng.integers(10, img_size - bw - 10))
                y1 = int(rng.integers(10, img_size - bh - 10))
                x2, y2 = x1 + bw, y1 + bh

                if cls_id == 0:  # drone (small cross silhouette)
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    cv2.line(frame, (x1, y1), (x2, y2), (230, 230, 235), 2)
                    cv2.line(frame, (x1, y2), (x2, y1), (230, 230, 235), 2)
                    cv2.circle(frame, (cx, cy), max(3, bw // 6), (40, 180, 240), -1)
                elif cls_id == 1:  # military_vehicle (armored box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (65, 110, 75), -1)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 210, 195), 1)
                else:  # aircraft (delta wing shape)
                    pts = np.array(
                        [[(x1 + x2) // 2, y1], [x2, y2], [(x1 + x2) // 2, y2 - bh // 4], [x1, y2]],
                        dtype=np.int32,
                    )
                    cv2.fillPoly(frame, [pts], (185, 190, 200))

                xc = ((x1 + x2) / 2.0) / img_size
                yc = ((y1 + y2) / 2.0) / img_size
                nw = bw / img_size
                nh = bh / img_size
                label_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

            cv2.imwrite(str(img_dir / f"aerial_{split}_{idx:04d}.jpg"), frame)
            (lbl_dir / f"aerial_{split}_{idx:04d}.txt").write_text(
                "\n".join(label_lines) + "\n", encoding="utf-8"
            )

    yaml_path = out_dir / "dataset.yaml"
    _write_dataset_yaml(yaml_path, out_dir, SYNTHETIC_CLASSES)

    return yaml_path


def prepare_visdrone_subset(
    out_dir: Path,
    num_train: int = 400,
    num_val: int = 100,
    seed: int = 42,
) -> Path:
    """Download VisDrone via Ultralytics and build a clean subset for fast T4 benchmarking."""
    from ultralytics.data.utils import check_det_dataset

    print("[Dataset] Checking / downloading VisDrone via Ultralytics...")
    vd_info = check_det_dataset("VisDrone.yaml")
    vd_root = Path(vd_info["path"])

    rng = random.Random(seed)
    split_specs = [("train", num_train), ("val", num_val)]

    for split_name, limit in split_specs:
        if (vd_root / "images" / split_name).exists():
            src_img_dir, src_lbls = vd_root / "images" / split_name, vd_root / "labels" / split_name
        else:
            src_img_dir = vd_root / f"VisDrone2019-DET-{split_name}" / "images"
            src_lbls = vd_root / f"VisDrone2019-DET-{split_name}" / "labels"
        src_imgs = sorted(src_img_dir.glob("*.jpg"))

        # Filter to images that have non-empty valid label files
        paired = [p for p in src_imgs if (src_lbls / f"{p.stem}.txt").exists()]
        rng.shuffle(paired)
        selected = paired[: min(limit, len(paired))]

        dst_img_dir = out_dir / "images" / split_name
        dst_lbl_dir = out_dir / "labels" / split_name
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in selected:
            shutil.copy2(img_path, dst_img_dir / img_path.name)
            shutil.copy2(src_lbls / f"{img_path.stem}.txt", dst_lbl_dir / f"{img_path.stem}.txt")

        print(f"[Dataset] Copied {len(selected)} {split_name} aerial frames to {dst_img_dir}")

    yaml_path = out_dir / "dataset.yaml"
    _write_dataset_yaml(yaml_path, out_dir, VISDRONE_CLASSES)

    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare aerial dataset and run annotation QA.")
    parser.add_argument(
        "--mode",
        type=str,
        default="visdrone",
        choices=["visdrone", "synthetic"],
        help="Use 'visdrone' for real UAV footage or 'synthetic' for offline smoke testing.",
    )
    parser.add_argument("--out_dir", type=str, default="data/aerial_subset", help="Output dataset root.")
    parser.add_argument("--num_train", type=int, default=400, help="Number of training images.")
    parser.add_argument("--num_val", type=int, default=100, help="Number of validation images.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.mode == "visdrone":
        yaml_path = prepare_visdrone_subset(out_dir, num_train=args.num_train, num_val=args.num_val)
        class_names = VISDRONE_CLASSES
    else:
        yaml_path = generate_synthetic_yolo_dataset(
            out_dir, num_train=args.num_train, num_val=args.num_val
        )
        class_names = SYNTHETIC_CLASSES

    # Run automated annotation quality audit on both splits
    audit_report = {
        "train": audit_yolo_dataset(out_dir / "images/train", out_dir / "labels/train", class_names),
        "val": audit_yolo_dataset(out_dir / "images/val", out_dir / "labels/val", class_names),
    }

    report_path = out_dir / "annotation_audit_report.json"
    report_path.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")

    # Export COCO JSON copy of val split to validate YOLO <-> COCO interoperability
    coco_path = yolo_to_coco(
        out_dir / "images/val",
        out_dir / "labels/val",
        class_names,
        out_dir / "annotations_val_coco.json",
    )

    print("\n=== Annotation QA Audit Summary ===")
    print(json.dumps(audit_report, indent=2))
    print(f"\nDataset YAML ready: {yaml_path}")
    print(f"COCO export ready:  {coco_path}")


if __name__ == "__main__":
    main()
