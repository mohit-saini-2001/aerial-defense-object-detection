"""Aerial & Drone Object Detection package.

Provides dataset annotation quality auditing, YOLO <-> COCO format conversion,
and side-by-side visualization helpers for comparing CNN (YOLO) and Vision
Transformer (RT-DETR) aerial object detectors.
"""

from .annotation_utils import (
    audit_yolo_dataset,
    yolo_to_coco,
    coco_to_yolo,
)

__all__ = [
    "audit_yolo_dataset",
    "yolo_to_coco",
    "coco_to_yolo",
]
