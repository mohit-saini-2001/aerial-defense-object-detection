"""Data Annotation Quality Auditing & Format Conversion Utilities (YOLO <-> COCO).

Defense and UAV detection datasets frequently contain noisy labels, clipped
bounding boxes near frame borders, severe class imbalance, and a high ratio
of small targets (< 32x32 px). This module provides:

    1. `audit_yolo_dataset`: Scans a YOLO-formatted dataset split to detect
       missing/empty labels, out-of-range normalized boxes, degenerate zero-area
       boxes, class frequency imbalance, and COCO-scale small/medium/large
       object size ratios.
    2. `yolo_to_coco`: Exports YOLO `.txt` annotations into standard COCO `.json`
       format for CVAT/Roboflow import or pycocotools evaluation.
    3. `coco_to_yolo`: Converts COCO `.json` exports (e.g., from CVAT/Roboflow)
       back into clean, bounds-clipped YOLO `.txt` label files.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2

SUPPORTED_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _load_class_names(yaml_path: Path) -> Dict[int, str]:
    """Read class ID -> name mapping from a standard Ultralytics dataset YAML."""
    import yaml

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    names = cfg.get("names", {})
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def audit_yolo_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    class_names: Optional[Dict[int, str]] = None,
) -> Dict:
    """Run a comprehensive annotation QA audit on a YOLO dataset split.

    Flags corrupt or out-of-bounds bounding boxes and profiles target scale
    distributions using COCO area thresholds:
        - Small target:  area < 32^2 px  (1,024 px^2)
        - Medium target: 32^2 <= area < 96^2 px
        - Large target:  area >= 96^2 px

    Args:
        images_dir: Directory containing split images.
        labels_dir: Directory containing matching `.txt` YOLO label files.
        class_names: Optional dict mapping class_id -> readable class name.

    Returns:
        Structured dictionary containing dataset health metrics and warnings.
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)

    img_files = sorted(
        [p for p in images_path.iterdir() if p.suffix.lower() in SUPPORTED_IMG_EXTS]
    )

    total_boxes = 0
    missing_label_files = 0
    empty_background_images = 0
    invalid_format_lines = 0
    out_of_bounds_boxes = 0
    degenerate_boxes = 0

    class_counts: Counter = Counter()
    scale_counts = {"small (<32px)": 0, "medium (32-96px)": 0, "large (>96px)": 0}

    for img_file in img_files:
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        label_file = labels_path / f"{img_file.stem}.txt"
        if not label_file.exists():
            missing_label_files += 1
            continue

        raw_lines = [
            ln.strip()
            for ln in label_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if not raw_lines:
            empty_background_images += 1
            continue

        for line in raw_lines:
            parts = line.split()
            if len(parts) < 5:
                invalid_format_lines += 1
                continue

            try:
                cls_id = int(float(parts[0]))
                xc, yc, bw, bh = map(float, parts[1:5])
            except ValueError:
                invalid_format_lines += 1
                continue

            # Validate normalized YOLO coordinates
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                out_of_bounds_boxes += 1

            px_w = bw * img_w
            px_h = bh * img_h
            area = px_w * px_h

            if px_w < 1.0 or px_h < 1.0:
                degenerate_boxes += 1
                continue

            total_boxes += 1
            class_counts[cls_id] += 1

            if area < 32 * 32:
                scale_counts["small (<32px)"] += 1
            elif area < 96 * 96:
                scale_counts["medium (32-96px)"] += 1
            else:
                scale_counts["large (>96px)"] += 1

    named_class_counts = {
        (class_names.get(cid, f"class_{cid}") if class_names else f"class_{cid}"): count
        for cid, count in sorted(class_counts.items())
    }

    small_ratio = (
        round((scale_counts["small (<32px)"] / total_boxes) * 100.0, 2)
        if total_boxes > 0
        else 0.0
    )

    return {
        "total_images": len(img_files),
        "total_annotations": total_boxes,
        "avg_objects_per_image": round(total_boxes / max(len(img_files), 1), 2),
        "missing_label_files": missing_label_files,
        "empty_background_images": empty_background_images,
        "invalid_format_lines": invalid_format_lines,
        "out_of_bounds_boxes": out_of_bounds_boxes,
        "degenerate_boxes": degenerate_boxes,
        "small_target_percentage": small_ratio,
        "scale_distribution": scale_counts,
        "class_distribution": named_class_counts,
    }


def yolo_to_coco(
    images_dir: str | Path,
    labels_dir: str | Path,
    class_names: Dict[int, str],
    output_json: str | Path,
) -> Path:
    """Convert a YOLO dataset split into standard COCO JSON format.

    Useful for importing labels into CVAT/Roboflow for manual bounding-box
    audits or running standard COCO evaluation tools.
    """
    images_path = Path(images_dir)
    labels_path = Path(labels_dir)

    coco: Dict = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": int(cid), "name": str(name), "supercategory": "aerial_target"}
            for cid, name in sorted(class_names.items())
        ],
    }

    ann_id = 1
    img_files = sorted(
        [p for p in images_path.iterdir() if p.suffix.lower() in SUPPORTED_IMG_EXTS]
    )

    for img_id, img_file in enumerate(img_files, start=1):
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        h, w = img.shape[:2]

        coco["images"].append(
            {
                "id": img_id,
                "file_name": img_file.name,
                "width": w,
                "height": h,
            }
        )

        label_file = labels_path / f"{img_file.stem}.txt"
        if not label_file.exists():
            continue

        for line in label_file.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])

            # Convert normalized center-xywh -> absolute top-left-xywh
            abs_w = bw * w
            abs_h = bh * h
            x_min = max(0.0, (xc * w) - (abs_w / 2.0))
            y_min = max(0.0, (yc * h) - (abs_h / 2.0))

            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [round(x_min, 2), round(y_min, 2), round(abs_w, 2), round(abs_h, 2)],
                    "area": round(abs_w * abs_h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2)
    return output_path


def coco_to_yolo(
    coco_json: str | Path,
    output_labels_dir: str | Path,
) -> Tuple[int, Dict[int, str]]:
    """Convert a COCO JSON annotation file into clipped YOLO `.txt` label files.

    Automatically normalizes and clips bounding boxes to [0.0, 1.0] to prevent
    training crashes from slightly overhanging manual annotations.
    """
    with open(coco_json, "r", encoding="utf-8") as f:
        coco = json.load(f)

    out_dir = Path(output_labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Remap arbitrary COCO category IDs to contiguous 0-indexed YOLO class IDs
    sorted_cats = sorted(coco.get("categories", []), key=lambda c: c["id"])
    cat_id_to_yolo = {c["id"]: idx for idx, c in enumerate(sorted_cats)}
    yolo_names = {idx: c["name"] for idx, c in enumerate(sorted_cats)}

    img_meta = {img["id"]: img for img in coco.get("images", [])}
    anns_by_img: Dict[int, List[str]] = {img_id: [] for img_id in img_meta}

    for ann in coco.get("annotations", []):
        img_id = ann["image_id"]
        if img_id not in img_meta or ann["category_id"] not in cat_id_to_yolo:
            continue

        img_w = float(img_meta[img_id]["width"])
        img_h = float(img_meta[img_id]["height"])
        x_min, y_min, bw, bh = ann["bbox"]

        # Clip box inside frame boundaries before normalization
        x1 = max(0.0, min(img_w, float(x_min)))
        y1 = max(0.0, min(img_h, float(y_min)))
        x2 = max(0.0, min(img_w, float(x_min + bw)))
        y2 = max(0.0, min(img_h, float(y_min + bh)))

        clean_w = x2 - x1
        clean_h = y2 - y1
        if clean_w <= 1.0 or clean_h <= 1.0:
            continue

        xc = ((x1 + x2) / 2.0) / img_w
        yc = ((y1 + y2) / 2.0) / img_h
        nw = clean_w / img_w
        nh = clean_h / img_h

        yolo_cls = cat_id_to_yolo[ann["category_id"]]
        anns_by_img[img_id].append(f"{yolo_cls} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

    written = 0
    for img_id, lines in anns_by_img.items():
        stem = Path(img_meta[img_id]["file_name"]).stem
        label_file = out_dir / f"{stem}.txt"
        label_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        written += 1

    return written, yolo_names
