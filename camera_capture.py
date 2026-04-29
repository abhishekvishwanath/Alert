from __future__ import annotations

import time
from typing import Any

import cv2


class PiCameraCapture:
    """OpenCV-like wrapper around picamera2 capture."""

    def __init__(self, cam: Any):
        self.cam = cam
        self._opened = True

    def read(self) -> tuple[bool, Any]:
        raw = self.cam.capture_array()
        if raw is None:
            return False, None
        if raw.ndim == 3 and raw.shape[2] == 4:
            # XBGR8888: drop alpha
            frame_bgr = raw[..., :3].copy()
        else:
            # picamera2 RGB888 may already come BGR-ordered depending on platform.
            frame_bgr = raw.copy()
        return True, frame_bgr

    def isOpened(self) -> bool:  # noqa: N802
        return self._opened

    def release(self) -> None:
        if self._opened:
            self.cam.stop()
            self._opened = False

    def set(self, *_args: Any) -> bool:
        return True


def open_camera(
    *,
    use_picamera: bool,
    camera_index: int,
    width: int,
    height: int,
    fps: int,
) -> tuple[Any, str]:
    """
    Open Raspberry Pi camera (picamera2) or fallback to OpenCV VideoCapture.
    Returns (capture, source_name).
    """
    if use_picamera:
        try:
            from picamera2 import Picamera2  # type: ignore[import-not-found]

            picam = Picamera2()
            cfg = picam.create_video_configuration(
                main={"size": (width, height), "format": "RGB888"},
                controls={"FrameRate": fps},
            )
            picam.configure(cfg)
            picam.start()
            time.sleep(1.0)
            return PiCameraCapture(picam), "picamera2"
        except Exception:
            pass

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap, f"opencv:{camera_index}"
