from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from mediapipe.tasks.python.core import base_options
from mediapipe.tasks.python.vision import pose_landmarker
from mediapipe.tasks.python import vision
import mediapipe as mp

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
_MODEL_PATH = Path(__file__).with_name("pose_landmarker_lite.task")

# BlazePose connections (subset sufficient for a clear skeleton)
_POSE_CONNECTIONS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (27, 29),
    (29, 31),
    (24, 26),
    (26, 28),
    (28, 30),
    (30, 32),
]

_LANDMARK_COLOR = (0, 255, 255)
_CONNECTION_COLOR = (0, 255, 0)

_LANDMARKER: pose_landmarker.PoseLandmarker | None = None


def _cpu_only() -> bool:
    return os.environ.get("MEDIAPIPE_CPU_ONLY", "").strip() in (
        "1",
        "true",
        "True",
        "yes",
    ) or os.environ.get("RASPBERRY_PI", "").strip() in ("1", "true", "True", "yes")


def _ensure_model_file() -> None:
    if _MODEL_PATH.exists():
        return
    tmp_path = _MODEL_PATH.with_suffix(".tmp")
    urllib.request.urlretrieve(_MODEL_URL, tmp_path)  # noqa: S310
    tmp_path.replace(_MODEL_PATH)


def _get_landmarker() -> pose_landmarker.PoseLandmarker:
    global _LANDMARKER
    if _LANDMARKER is not None:
        return _LANDMARKER

    _ensure_model_file()
    bo = base_options.BaseOptions(model_asset_path=str(_MODEL_PATH))
    if _cpu_only():
        bo.delegate = base_options.BaseOptions.Delegate.CPU

    options = pose_landmarker.PoseLandmarkerOptions(
        base_options=bo,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=float(os.environ.get("MP_MIN_POSE_DET_CONF", "0.5")),
        min_pose_presence_confidence=float(os.environ.get("MP_MIN_POSE_PRESENCE_CONF", "0.5")),
        min_tracking_confidence=float(os.environ.get("MP_MIN_TRACKING_CONF", "0.5")),
        output_segmentation_masks=False,
    )
    _LANDMARKER = pose_landmarker.PoseLandmarker.create_from_options(options)
    return _LANDMARKER


def get_pose(
    frame: np.ndarray,
    *,
    draw_skeleton: bool = False,
) -> List[Tuple[float, float, float, float]]:
    """
    Pose landmarks as (x_px, y_px, z, visibility). Lite model + optional overlay.

    Set draw_skeleton=True for debug UI; keep False on Raspberry Pi to save time.
    """
    if frame is None or frame.size == 0:
        return []

    h, w = frame.shape[:2]
    landmarker = _get_landmarker()

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    ts_ms = int(time.monotonic() * 1000)
    result = landmarker.detect_for_video(mp_image, ts_ms)

    if not result.pose_landmarks:
        return []

    lms = result.pose_landmarks[0]
    coords: List[Tuple[float, float, float, float]] = []
    pts: List[Tuple[int, int]] = []
    for lm in lms:
        x_px = float(lm.x * w)
        y_px = float(lm.y * h)
        coords.append((x_px, y_px, float(lm.z), float(getattr(lm, "visibility", 1.0))))
        pts.append((int(x_px), int(y_px)))

    if draw_skeleton:
        for a, b in _POSE_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame, pts[a], pts[b], _CONNECTION_COLOR, 2)
        for (x, y) in pts:
            cv2.circle(frame, (x, y), 2, _LANDMARK_COLOR, -1)

    return coords
