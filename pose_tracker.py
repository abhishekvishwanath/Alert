from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional, Tuple

# MediaPipe Pose landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_WRIST = 15
RIGHT_WRIST = 16


Point2D = Tuple[float, float]


@dataclass
class PoseVelocityTracker:
    """
    Tracks previous frame landmark positions and computes per-landmark velocity.

    - Positions are expected in pixels (x, y).
    - Velocities are returned in pixels/second.
    - Designed to be used per-person (keyed by a stable id).
    """

    prev_t: Dict[str, float] = field(default_factory=dict)
    prev_xy: Dict[str, Dict[int, Point2D]] = field(default_factory=dict)

    def update(
        self,
        person_id: str,
        t: float,
        landmarks_xy: Dict[int, Point2D],
        *,
        indices: Iterable[int] = (LEFT_WRIST, RIGHT_WRIST, LEFT_SHOULDER, RIGHT_SHOULDER),
    ) -> Dict[int, float]:
        """
        Returns speed (magnitude) for requested indices, in px/s.
        """
        speeds: Dict[int, float] = {}

        prev_t = self.prev_t.get(person_id)
        prev_xy_map = self.prev_xy.get(person_id)
        if prev_t is None or prev_xy_map is None:
            self.prev_t[person_id] = t
            self.prev_xy[person_id] = {i: landmarks_xy[i] for i in indices if i in landmarks_xy}
            return speeds

        dt = t - prev_t
        if dt <= 1e-6:
            return speeds

        for i in indices:
            p = landmarks_xy.get(i)
            q = prev_xy_map.get(i) if prev_xy_map is not None else None
            if p is None or q is None:
                continue
            dx = p[0] - q[0]
            dy = p[1] - q[1]
            speeds[i] = math.hypot(dx, dy) / dt

        self.prev_t[person_id] = t
        self.prev_xy[person_id] = {i: landmarks_xy[i] for i in indices if i in landmarks_xy}
        return speeds

    def clear(self, person_id: Optional[str] = None) -> None:
        if person_id is None:
            self.prev_t.clear()
            self.prev_xy.clear()
            return
        self.prev_t.pop(person_id, None)
        self.prev_xy.pop(person_id, None)

