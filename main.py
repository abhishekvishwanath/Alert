import math
import os
import time

import cv2

from camera_capture import open_camera
from hardware_alarm import cleanup_alarm, trigger_alarm
from person_tracker import PersonBoxTracker
from pose_tracker import (
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    PoseVelocityTracker,
)
from threat_detector import detect_threat
from yolo_detector import detect_people, draw_person_boxes


def _pi_mode() -> bool:
    return os.environ.get("RASPBERRY_PI", "").strip().lower() in ("1", "true", "yes")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in ("0", "false", "no")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def main() -> None:
    pi = _pi_mode()

    enable_pose = os.environ.get("ENABLE_POSE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    get_pose = None
    if enable_pose:
        from pose_detector import get_pose as _get_pose  # noqa: PLC0415

        get_pose = _get_pose

    # Raspberry Pi–friendly defaults (override with env)
    target_width = _env_int("FRAME_WIDTH", 320 if pi else 640)
    pose_every_n = max(1, _env_int("POSE_EVERY_N", 3 if pi else 2))
    yolo_every_n = max(1, _env_int("YOLO_EVERY_N", 2 if pi else 1))
    max_pose_people = max(1, _env_int("MAX_POSE_PEOPLE", 6 if pi else 10))
    draw_yolo = _env_bool("YOLO_DRAW", not pi)
    draw_pose = _env_bool("POSE_DRAW_SKELETON", False)

    headless = _env_bool("HEADLESS", pi and not os.environ.get("DISPLAY"))
    cam_index = _env_int("CAMERA_INDEX", 0)
    cam_fps = max(5, _env_int("CAMERA_FPS", 15 if pi else 20))
    use_picamera = _env_bool("USE_PICAMERA", pi)

    cap, camera_source = open_camera(
        use_picamera=use_picamera,
        camera_index=cam_index,
        width=target_width,
        height=max(240, int(target_width * 3 / 4)),
        fps=cam_fps,
    )
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera source: {camera_source}")

    # Smaller camera buffers reduce latency on Pi
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    window_name = "Alert (q or ESC to quit)"
    if not headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    print(f"[INFO] camera_source={camera_source} use_picamera={use_picamera} fps={cam_fps}", flush=True)

    tracker = PoseVelocityTracker()
    match_px = max(60.0, 0.18 * float(target_width))
    box_tracker = PersonBoxTracker(max_match_dist_px=match_px)
    prev_landmarks_by_person: dict[str, list[tuple[float, float, float, float]]] = {}
    last_alert_t = 0.0
    last_pose_monotonic: float | None = None
    frame_idx = 0
    cached_boxes: list[tuple[int, int, int, int, float]] = []
    alert_cooldown_s = float(os.environ.get("ALERT_COOLDOWN_S", "1.0"))
    require_both_fast = _env_bool("THREAT_REQUIRE_BOTH_FAST", True)
    threat_confirm_streak = max(1, _env_int("THREAT_CONFIRM_STREAK", 2))
    threat_score_for_streak = _env_int("THREAT_SCORE_FOR_STREAK", 8)
    last_threat_score = 0
    last_threat_reason = "no threat indicators"
    threat_streak = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1

            h0, w0 = frame.shape[:2]
            if w0 > target_width:
                scale = target_width / float(w0)
                frame = cv2.resize(
                    frame,
                    (int(w0 * scale), int(h0 * scale)),
                    interpolation=cv2.INTER_AREA,
                )

            run_yolo = (frame_idx % yolo_every_n) == 0 or not cached_boxes
            if run_yolo:
                cached_boxes = detect_people(frame, draw=draw_yolo)
            elif draw_yolo:
                draw_person_boxes(frame, cached_boxes)

            boxes = cached_boxes
            h, w = frame.shape[:2]
            now = time.monotonic()
            run_pose = enable_pose and (frame_idx % pose_every_n) == 0
            curr_landmarks_by_person: dict[str, list[tuple[float, float, float, float]]] = (
                {} if run_pose else dict(prev_landmarks_by_person)
            )

            tracked = box_tracker.update(boxes)
            active_ids = {tid for tid, _ in tracked}
            for stale in list(tracker.prev_t.keys()):
                if stale not in active_ids:
                    tracker.clear(stale)

            pose_targets = tracked[:max_pose_people]

            for track_id, (x1, y1, x2, y2, _conf) in pose_targets:
                x1c = max(0, min(w - 1, x1))
                y1c = max(0, min(h - 1, y1))
                x2c = max(0, min(w, x2))
                y2c = max(0, min(h, y2))
                if x2c <= x1c or y2c <= y1c:
                    continue

                roi = frame[y1c:y2c, x1c:x2c]
                if roi.size == 0:
                    continue

                if (not run_pose) or (get_pose is None):
                    continue
                coords = get_pose(roi, draw_skeleton=draw_pose)
                if not coords:
                    tracker.clear(track_id)
                    continue

                pid = track_id
                coords_full = [(x1c + x, y1c + y, z, vis) for (x, y, z, vis) in coords]
                curr_landmarks_by_person[pid] = coords_full

                lm_xy = {i: (c[0], c[1]) for i, c in enumerate(coords_full)}
                speeds = tracker.update(pid, now, lm_xy)

                def _spd(i: int) -> float:
                    return float(speeds.get(i, 0.0))

                if not headless:
                    cv2.putText(
                        frame,
                        f"LW {_spd(LEFT_WRIST):.0f} RW {_spd(RIGHT_WRIST):.0f} "
                        f"LS {_spd(LEFT_SHOULDER):.0f} RS {_spd(RIGHT_SHOULDER):.0f} px/s",
                        (x1c, max(20, y1c - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            dt_pose: float | None = None
            if run_pose:
                if last_pose_monotonic is None:
                    dt_pose = 1.0 / 30.0
                else:
                    dt_pose = max(1.0 / 60.0, now - last_pose_monotonic)
                last_pose_monotonic = now

            diag = math.hypot(float(w), float(h))
            if run_pose:
                threat_score, threat_reason = detect_threat(
                    curr_landmarks_by_person,
                    prev_landmarks_by_person,
                    pose_stride=pose_every_n,
                    dt_pose_seconds=dt_pose,
                    image_diag_px=diag,
                    hand_disp_thresh_px=float(os.environ.get("THREAT_HAND_DISP_PX", "34")),
                    hand_speed_thresh_px_s=float(os.environ.get("THREAT_HAND_SPEED_PX_S", "240")),
                    fall_disp_thresh_px=float(os.environ.get("THREAT_FALL_DISP_PX", "62")),
                    fall_speed_thresh_px_s=float(os.environ.get("THREAT_FALL_SPEED_PX_S", "260")),
                    close_distance_thresh_px=float(os.environ.get("THREAT_CLOSE_DIST_PX", "110")),
                    contact_distance_thresh_px=float(os.environ.get("THREAT_CONTACT_DIST_PX", "55")),
                    fast_motion_disp_thresh_px=float(os.environ.get("THREAT_PAIR_DISP_PX", "34")),
                    fast_motion_speed_thresh_px_s=float(os.environ.get("THREAT_PAIR_SPEED_PX_S", "220")),
                    require_both_fast_when_close=require_both_fast,
                    max_motion_frac_of_diag=float(os.environ.get("THREAT_MAX_MOTION_FRAC_DIAG", "0.32")),
                )
                last_threat_score = threat_score
                last_threat_reason = threat_reason
                # Contact-only detector returns score=10 when contact is detected.
                contact_now = threat_score > 0
            else:
                threat_score = last_threat_score
                threat_reason = last_threat_reason
                contact_now = False

            is_threat = contact_now
            reason_text = threat_reason.strip() if threat_reason else "no threat indicators"
            if len(reason_text) > 70:
                reason_text = reason_text[:67] + "..."

            color = (0, 0, 255) if is_threat else (0, 255, 0)
            if not headless:
                cv2.putText(
                    frame,
                    f"threat score: {threat_score}/10",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"reason: {reason_text}",
                    (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            if is_threat:
                if not headless:
                    cv2.rectangle(frame, (2, 2), (w - 3, h - 3), (0, 0, 255), 4)
                    cv2.putText(
                        frame,
                        "THREAT DETECTED",
                        (10, 135),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.1,
                        (0, 0, 255),
                        3,
                        cv2.LINE_AA,
                    )
                if now - last_alert_t >= alert_cooldown_s:
                    trigger_alarm(f"threat_score={threat_score}/10 reason={threat_reason}")
                    last_alert_t = now

            if not headless:
                cv2.putText(
                    frame,
                    f"people: {len(boxes)}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, frame)
            prev_landmarks_by_person = curr_landmarks_by_person

            if not headless:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                time.sleep(0.005)
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()
        cleanup_alarm()


if __name__ == "__main__":
    main()
