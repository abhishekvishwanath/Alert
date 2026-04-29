from __future__ import annotations

import math
from typing import Dict, List, Tuple

# (x1, y1, x2, y2, conf)
PersonBox = Tuple[int, int, int, int, float]


def _center(b: PersonBox) -> Tuple[float, float]:
    x1, y1, x2, y2, _ = b
    return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


class PersonBoxTracker:
    """
    Greedy nearest-neighbor matching of detections to stable string IDs.

    Without this, person index flips when YOLO box order changes, which breaks
    pose history and multi-person threat logic.
    """

    def __init__(self, max_match_dist_px: float) -> None:
        self._max_dist = max(20.0, float(max_match_dist_px))
        self._next_numeric = 0
        self._centers: Dict[str, Tuple[float, float]] = {}

    def update(self, boxes: List[PersonBox]) -> List[Tuple[str, PersonBox]]:
        """Return (track_id, box) for each detection; boxes should be conf-descending."""
        if not boxes:
            self._centers.clear()
            return []

        cur_c = [_center(b) for b in boxes]
        prev_ids = list(self._centers.keys())
        prev_pts = [self._centers[i] for i in prev_ids]

        pairs: List[Tuple[float, int, int, str]] = []
        for bi in range(len(boxes)):
            for pj, pid in enumerate(prev_ids):
                d = math.hypot(cur_c[bi][0] - prev_pts[pj][0], cur_c[bi][1] - prev_pts[pj][1])
                if d <= self._max_dist:
                    pairs.append((d, bi, pj, pid))
        pairs.sort(key=lambda x: x[0])

        used_b: set[int] = set()
        used_p: set[int] = set()
        assigned: Dict[int, str] = {}
        for _d, bi, pj, pid in pairs:
            if bi in used_b or pj in used_p:
                continue
            used_b.add(bi)
            used_p.add(pj)
            assigned[bi] = pid

        new_centers: Dict[str, Tuple[float, float]] = {}
        out: List[Tuple[str, PersonBox]] = []
        for bi, b in enumerate(boxes):
            tid = assigned.get(bi)
            if tid is None:
                tid = str(self._next_numeric)
                self._next_numeric += 1
            new_centers[tid] = cur_c[bi]
            out.append((tid, b))

        self._centers = new_centers
        return out
