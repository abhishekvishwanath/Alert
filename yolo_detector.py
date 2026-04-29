from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

# COCO class id for 'person' is 0
_PERSON_CLASS_ID = 0

_ROOT = Path(__file__).resolve().parent
_MODEL_PATH = os.environ.get("YOLO_MODEL", str(_ROOT / "yolov8n.pt"))

# Load once; yolov8n is the smallest default YOLOv8
_MODEL = YOLO(_MODEL_PATH)


def detect_people(
    frame: np.ndarray,
    *,
    draw: bool = True,
    imgsz: int | None = None,
) -> List[Tuple[int, int, int, int, float]]:
    """
    YOLOv8n person detection. Tuned for CPU / Raspberry Pi via env:

    YOLO_IMGSZ (default 320), YOLO_CONF (0.35), YOLO_DEVICE (cpu),
    YOLO_MAX_DET (3)
    """
    if imgsz is None:
        imgsz = int(os.environ.get("YOLO_IMGSZ", "320"))
    conf = float(os.environ.get("YOLO_CONF", "0.35"))
    device = os.environ.get("YOLO_DEVICE", "cpu")
    max_det = int(os.environ.get("YOLO_MAX_DET", "10"))

    results = _MODEL.predict(
        frame,
        verbose=False,
        imgsz=imgsz,
        conf=conf,
        device=device,
        half=False,
        max_det=max_det,
        classes=[_PERSON_CLASS_ID],
    )
    if not results:
        return []

    person_boxes: List[Tuple[int, int, int, int, float]] = []
    r0 = results[0]
    if r0.boxes is None:
        return []

    for b in r0.boxes:
        cls = int(b.cls.item()) if b.cls is not None else -1
        if cls != _PERSON_CLASS_ID:
            continue

        x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
        conf_v = float(b.conf.item()) if b.conf is not None else 0.0
        person_boxes.append((x1, y1, x2, y2, conf_v))

        if draw:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"person {conf_v:.2f}",
                (x1, max(0, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    # Highest-confidence first (helps when limiting pose to top-K)
    person_boxes.sort(key=lambda t: t[4], reverse=True)
    return person_boxes


def draw_person_boxes(
    frame: np.ndarray, boxes: List[Tuple[int, int, int, int, float]]
) -> None:
    """Redraw cached detections when YOLO is skipped on alternate frames."""
    for x1, y1, x2, y2, conf_v in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"person {conf_v:.2f}",
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
