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

# Stricter visibility reduces noisy wrist "teleport" false positives
_VIS_TORSO = 0.45
_VIS_WRIST = 0.52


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
    hand_speed_thresh_px_s: float = 200.0,
    fall_disp_thresh_px: float = 62.0,
    fall_speed_thresh_px_s: float = 220.0,
    close_distance_thresh_px: float = 130.0,
    fast_motion_disp_thresh_px: float = 26.0,
    fast_motion_speed_thresh_px_s: float = 140.0,
    require_both_fast_when_close: bool = True,
    max_motion_frac_of_diag: float = 0.32,
) -> Tuple[int, str]:
    """
    Heuristic threat scoring (0–10). Uses torso-relative hand motion to reduce
    false positives from walking, swaying, and global bounding-box drift.
    """
    curr, prev = _to_multi(landmarks, previous_landmarks)
    stride = max(1, int(pose_stride))
    dt = float(dt_pose_seconds) if dt_pose_seconds is not None and dt_pose_seconds > 1e-4 else None

    diag = float(image_diag_px) if image_diag_px is not None and image_diag_px > 1.0 else 720.0
    jump_reject = max(80.0, float(max_motion_frac_of_diag) * diag)

    close_thr = float(close_distance_thresh_px)
    close_thr = min(close_thr, 0.22 * diag)

    score = 0
    reasons: List[str] = []

    pair_fast: Dict[str, bool] = {}

    for pid, lm in curr.items():
        prev_lm = prev.get(pid)
        if not prev_lm:
            continue

        raw_hand = _mean_hand_displacement_torso_relative(lm, prev_lm)
        if raw_hand is None:
            continue
        if raw_hand > jump_reject:
            continue

        eff_per_frame = raw_hand / stride

        if dt is not None:
            v_hand = raw_hand / dt
            hand_hit = v_hand >= hand_speed_thresh_px_s
            hand_lbl = f"{v_hand:.0f}px/s (rel)"
            pair_hit = v_hand >= fast_motion_speed_thresh_px_s
        else:
            hand_hit = eff_per_frame >= hand_disp_thresh_px
            hand_lbl = f"{eff_per_frame:.1f}px/frm (rel, ÷{stride})"
            pair_hit = eff_per_frame >= fast_motion_disp_thresh_px

        pair_fast[pid] = pair_hit

        if hand_hit:
            score += 3
            reasons.append(f"{pid}: high hand motion ({hand_lbl})")

        raw_down = _downward_delta(lm, prev_lm)
        if raw_down is not None and raw_down > 0:
            if raw_down > jump_reject:
                continue
            if dt is not None:
                v_down = raw_down / dt
                fall_hit = v_down >= fall_speed_thresh_px_s
                fall_lbl = f"{v_down:.0f}px/s drop"
            else:
                eff_d = raw_down / stride
                v_down = eff_d
                fall_hit = eff_d >= fall_disp_thresh_px
                fall_lbl = f"{eff_d:.1f}px/frm drop (÷{stride})"

            if fall_hit:
                score += 5
                reasons.append(f"{pid}: rapid downward torso ({fall_lbl})")

    ids = list(curr.keys())
    centroids: Dict[str, Tuple[float, float]] = {}
    for pid in ids:
        c = _centroid(curr[pid])
        if c is not None:
            centroids[pid] = c

    close_and_fast = False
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

            fa = pair_fast.get(a, False)
            fb = pair_fast.get(b, False)
            if require_both_fast_when_close:
                mutual = fa and fb
            else:
                mutual = fa or fb

            if mutual:
                close_and_fast = True
                if require_both_fast_when_close:
                    reasons.append(f"{a}&{b}: close ({dist:.0f}px) + mutual fast motion")
                else:
                    reasons.append(f"{a}&{b}: close ({dist:.0f}px) + fast motion")
                break
        if close_and_fast:
            break

    if close_and_fast:
        score += 4

    score = max(0, min(10, score))
    if not reasons:
        return score, "no threat indicators"
    return score, "; ".join(reasons)
