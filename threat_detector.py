from __future__ import annotations

import math
from typing import Dict, List, Mapping, Optional, Tuple, Union

# MediaPipe Pose landmark indices (same as in pose_tracker.py)
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24

Landmark = Tuple[float, float, float, float]  # (x_px, y_px, z, visibility)
Landmarks = List[Landmark]
MultiLandmarks = Mapping[str, Landmarks]

# Contact-only mode should be permissive: wrist/torso visibility can drop
# heavily during occlusion (hands touching/overlapping).
_VIS_TORSO = 0.25
_VIS_WRIST = 0.25


def _xy(landmarks: Landmarks, idx: int, min_vis: float) -> Optional[Tuple[float, float]]:
    if idx < 0 or idx >= len(landmarks):
        return None
    x, y, _z, vis = landmarks[idx]
    if vis is not None and float(vis) < min_vis:
        return None
    return float(x), float(y)


def _shoulder_centers(
    lm: Landmarks, prev_lm: Landmarks
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    ls = _xy(lm, LEFT_SHOULDER, _VIS_TORSO)
    rs = _xy(lm, RIGHT_SHOULDER, _VIS_TORSO)
    l0 = _xy(prev_lm, LEFT_SHOULDER, _VIS_TORSO)
    r0 = _xy(prev_lm, RIGHT_SHOULDER, _VIS_TORSO)
    if ls is None or rs is None or l0 is None or r0 is None:
        return None
    mid = ((ls[0] + rs[0]) * 0.5, (ls[1] + rs[1]) * 0.5)
    mid0 = ((l0[0] + r0[0]) * 0.5, (l0[1] + r0[1]) * 0.5)
    return mid, mid0


def _mean_hand_displacement_torso_relative(lm: Landmarks, prev_lm: Landmarks) -> Optional[float]:
    """
    Average wrist motion relative to shoulder midpoint — ignores walking / camera pan
    that moves the whole upper body together.
    """
    mids = _shoulder_centers(lm, prev_lm)
    if mids is None:
        return None
    mid, mid0 = mids
    dists: List[float] = []
    for idx in (LEFT_WRIST, RIGHT_WRIST):
        p = _xy(lm, idx, _VIS_WRIST)
        q = _xy(prev_lm, idx, _VIS_WRIST)
        if p is None or q is None:
            continue
        rel_p = (p[0] - mid[0], p[1] - mid[1])
        rel_q = (q[0] - mid0[0], q[1] - mid0[1])
        dists.append(math.hypot(rel_p[0] - rel_q[0], rel_p[1] - rel_q[1]))
    if len(dists) < 2:
        return None
    return sum(dists) / len(dists)


def _centroid(landmarks: Landmarks) -> Optional[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP):
        p = _xy(landmarks, idx, _VIS_TORSO)
        if p is not None:
            pts.append(p)
    if len(pts) < 2:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _min_contact_distance(a_lm: Landmarks, b_lm: Landmarks) -> Optional[float]:
    """
    Estimate physical contact by checking the smallest wrist-to-wrist or
    wrist-to-torso distance between two people.
    """
    a_pts: List[Tuple[float, float]] = []
    b_pts: List[Tuple[float, float]] = []

    for idx in (LEFT_WRIST, RIGHT_WRIST):
        p = _xy(a_lm, idx, _VIS_WRIST)
        if p is not None:
            a_pts.append(p)
        q = _xy(b_lm, idx, _VIS_WRIST)
        if q is not None:
            b_pts.append(q)

    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP):
        p = _xy(a_lm, idx, _VIS_TORSO)
        if p is not None:
            a_pts.append(p)
        q = _xy(b_lm, idx, _VIS_TORSO)
        if q is not None:
            b_pts.append(q)

    if not a_pts or not b_pts:
        return None

    best: Optional[float] = None
    for pa in a_pts:
        for pb in b_pts:
            d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
            if best is None or d < best:
                best = d
    return best


def _downward_delta(landmarks: Landmarks, prev: Landmarks) -> Optional[float]:
    curr_pts: List[Tuple[float, float]] = []
    prev_pts: List[Tuple[float, float]] = []
    for idx in (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP):
        p = _xy(landmarks, idx, _VIS_TORSO)
        q = _xy(prev, idx, _VIS_TORSO)
        if p is None or q is None:
            continue
        curr_pts.append(p)
        prev_pts.append(q)
    if len(curr_pts) < 2:
        return None
    curr_y = sum(p[1] for p in curr_pts) / len(curr_pts)
    prev_y = sum(p[1] for p in prev_pts) / len(prev_pts)
    return curr_y - prev_y


def _to_multi(
    landmarks: Union[Landmarks, MultiLandmarks],
    previous_landmarks: Union[Landmarks, MultiLandmarks],
) -> Tuple[Dict[str, Landmarks], Dict[str, Landmarks]]:
    if isinstance(landmarks, Mapping) and isinstance(previous_landmarks, Mapping):
        return dict(landmarks), dict(previous_landmarks)
    if isinstance(landmarks, list) and isinstance(previous_landmarks, list):
        return {"0": landmarks}, {"0": previous_landmarks}
    raise TypeError(
        "landmarks and previous_landmarks must both be List[landmark] or both be Mapping[str, List[landmark]]."
    )


def detect_threat(
    landmarks: Union[Landmarks, MultiLandmarks],
    previous_landmarks: Union[Landmarks, MultiLandmarks],
    *,
    pose_stride: int = 1,
    dt_pose_seconds: Optional[float] = None,
    image_diag_px: Optional[float] = None,
    hand_disp_thresh_px: float = 32.0,
    hand_speed_thresh_px_s: float = 240.0,
    fall_disp_thresh_px: float = 62.0,
    fall_speed_thresh_px_s: float = 260.0,
    close_distance_thresh_px: float = 110.0,
    contact_distance_thresh_px: float = 55.0,
    fast_motion_disp_thresh_px: float = 34.0,
    fast_motion_speed_thresh_px_s: float = 220.0,
    require_both_fast_when_close: bool = True,
    max_motion_frac_of_diag: float = 0.32,
) -> Tuple[int, str]:
    """
    Contact-only threat scoring (0–10).

    Per your request: alarm only when "contact" between two people is detected.
    No thresholds on aggressive hand movement; only the estimated physical
    contact distance is used.
    """
    curr, _prev = _to_multi(landmarks, previous_landmarks)

    diag = float(image_diag_px) if image_diag_px is not None and image_diag_px > 1.0 else 720.0
    # We still need a distance threshold to define "contact", but we do NOT
    # incorporate any motion/aggression conditions.
    # Make it more tolerant to pose noise / pixel scaling.
    contact_thr = max(25.0, min(float(contact_distance_thresh_px) * 1.8, 0.12 * diag))

    ids = list(curr.keys())
    centroids: Dict[str, Tuple[float, float]] = {}
    for pid in ids:
        c = _centroid(curr[pid])
        if c is not None:
            centroids[pid] = c

    # Optional cheap prune: ignore pairs that are obviously far apart.
    # contact_thr is still the real decision criterion.
    # Prune pairs quickly, but keep it wide enough that contact isn't filtered out.
    close_thr = max(contact_thr, min(float(close_distance_thresh_px) * 1.5, 0.25 * diag))
    # If pose points for the wrists/torso are occluded, use centroid proximity as a fallback.
    centroid_contact_thr = 0.65 * close_thr

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            ca = centroids.get(a)
            cb = centroids.get(b)
            if ca is None or cb is None:
                continue
            dist = math.hypot(ca[0] - cb[0], ca[1] - cb[1])
            if dist > close_thr:
                continue

            contact_dist = _min_contact_distance(curr[a], curr[b])
            if contact_dist is not None:
                if contact_dist <= contact_thr:
                    return 10, f"{a}&{b}: contact ({contact_dist:.0f}px)"
            else:
                # Fallback: if the two bodies are very close, treat as contact.
                if dist <= centroid_contact_thr:
                    return 10, f"{a}&{b}: contact (centroid {dist:.0f}px)"

    return 0, "no contact"
