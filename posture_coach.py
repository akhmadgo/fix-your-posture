#!/usr/bin/env python3
"""
Posture coach: watches you from the side with a camera (an iPhone via
Continuity Camera works great), tracks ear / shoulder / hip with MediaPipe,
and sends a macOS notification when your head drifts forward for too long.

Usage:
    python posture_coach.py --list-cameras      # find your iPhone's camera index
    python posture_coach.py --camera 1          # run (add --preview to see the overlay)
    python posture_coach.py --camera 1 --popup  # show a live view on each nudge until you sit up

Everything runs locally. No video is saved or uploaded.
"""
import argparse
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_lite.task")

# MediaPipe pose landmark indices
L_EAR, R_EAR, L_SH, R_SH, L_HIP, R_HIP = 7, 8, 11, 12, 23, 24


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading pose model (~5 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def notify(title, message):
    """macOS notification; falls back to printing elsewhere."""
    if sys.platform == "darwin":
        script = f'display notification "{message}" with title "{title}" sound name "Glass"'
        subprocess.run(["osascript", "-e", script], check=False)
    print(f"[{time.strftime('%H:%M:%S')}] {title}: {message}")


def list_cameras(max_index=6):
    print("Probing cameras...")
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if ok:
            h, w = frame.shape[:2]
            print(f"  camera {i}: {w}x{h}")
        cap.release()
    print("Your iPhone (Continuity Camera) is usually 1 or 2; the built-in camera is usually 0.")


def angle_from_vertical(top, bottom):
    """Degrees the line bottom->top leans away from straight up (image y points down)."""
    dx = abs(top[0] - bottom[0])
    dy = bottom[1] - top[1]
    return math.degrees(math.atan2(dx, max(dy, 1e-6)))


def pick_side(lm):
    """Use whichever side of the body faces the camera (higher visibility)."""
    left = lm[L_EAR].visibility + lm[L_SH].visibility + lm[L_HIP].visibility
    right = lm[R_EAR].visibility + lm[R_SH].visibility + lm[R_HIP].visibility
    return (L_EAR, L_SH, L_HIP) if left >= right else (R_EAR, R_SH, R_HIP)


POPUP = "Fix your posture"


def show_popup(frame, neck, target, limit, first):
    """Live view that shrinks as the neck angle returns from limit to target."""
    left = 1.0 if neck is None else min(max((neck - target) / max(limit - target, 1e-6), 0.0), 1.0)
    h, w = frame.shape[:2]
    width = int(360 + 440 * left)
    img = cv2.resize(frame, (width, int(h * width / w)))
    color = (40, 40, 230) if left >= 1 else (0, 165, 255) if left > 0 else (80, 180, 80)
    text = "Sit tall" if left >= 1 else "Keep going" if left > 0 else "Hold it"
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), color, 12)
    cv2.putText(img, text, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    if first:
        cv2.namedWindow(POPUP, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(POPUP, img)
    if first:
        cv2.moveWindow(POPUP, 40, 60)
        cv2.setWindowProperty(POPUP, cv2.WND_PROP_TOPMOST, 1)
    cv2.waitKey(1)


def close_popup():
    cv2.destroyWindow(POPUP)
    cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser(description="Side-view posture coach")
    ap.add_argument("--camera", type=int, default=0, help="camera index (see --list-cameras)")
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--preview", action="store_true", help="show a window with the tracking overlay")
    ap.add_argument("--popup", action="store_true", help="on each nudge, show a live view until you sit up")
    ap.add_argument("--slack", type=float, default=12, help="degrees past your baseline that count as slouching")
    ap.add_argument("--hold", type=float, default=60, help="seconds of slouching before a nudge")
    ap.add_argument("--cooldown", type=float, default=300, help="min seconds between nudges")
    ap.add_argument("--calibrate", type=float, default=8, help="seconds to sit up straight at start")
    ap.add_argument("--baseline", type=float, help="known upright neck angle in degrees; skips calibration")
    ap.add_argument("--fps", type=float, default=5, help="frames analysed per second")
    args = ap.parse_args()

    if args.list_cameras:
        list_cameras()
        return

    ensure_model()
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"Couldn't open camera {args.camera}. Try --list-cameras.")

    if args.baseline is None:
        print(f"Sit up straight for {args.calibrate:.0f} seconds to calibrate...")
        notify("Posture coach", f"Sit up straight for {args.calibrate:.0f}s to calibrate")
    else:
        print(f"Baseline neck angle: {args.baseline:.1f} deg (set by --baseline). Watching now.")

    start = time.monotonic()
    calib, baseline = [], args.baseline
    smooth = None
    bad_since = None
    last_nudge = 0.0
    popup = False
    good_since = None
    last_seen = 0.0
    last_print = 0.0
    frame_gap = 1.0 / args.fps
    last_frame = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.2)
                continue
            now = time.monotonic()
            if now - last_frame < frame_gap:
                if args.preview and cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue
            last_frame = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(now * 1000)
            )

            status, neck = "no person", None
            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                e_i, s_i, h_i = pick_side(lm)
                h, w = frame.shape[:2]
                ear = (lm[e_i].x * w, lm[e_i].y * h)
                sh = (lm[s_i].x * w, lm[s_i].y * h)
                hip = (lm[h_i].x * w, lm[h_i].y * h)

                if min(lm[e_i].visibility, lm[s_i].visibility) > 0.5:
                    raw = angle_from_vertical(ear, sh)
                    smooth = raw if smooth is None else 0.7 * smooth + 0.3 * raw
                    neck = smooth

                    if baseline is None:
                        calib.append(raw)
                        status = "calibrating"
                        if now - start >= args.calibrate and len(calib) >= 5:
                            baseline = statistics.median(calib)
                            print(f"Baseline neck angle: {baseline:.1f} deg. Watching now.")
                            notify("Posture coach", "Calibrated. I'll nudge you if you slouch.")
                    else:
                        if neck > baseline + args.slack:
                            bad_since = bad_since or now
                            status = "slouching"
                            if now - bad_since >= args.hold and now - last_nudge >= args.cooldown:
                                mins = int((now - bad_since) // 60) or 1
                                notify("Sit tall", f"Head's been forward for {mins} min. Roll your shoulders back.")
                                last_nudge = now
                                if args.popup and not popup:
                                    popup = True
                                    popup_first = True
                        elif neck > baseline + args.slack * 0.6:
                            status = "drifting"
                        else:
                            status = "good"
                            bad_since = None

                if args.preview or popup:
                    color = {"good": (80, 180, 80), "drifting": (0, 165, 255)}.get(status, (40, 40, 230))
                    pts = [tuple(map(int, p)) for p in (ear, sh, hip)]
                    cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, color, 3)
                    for p in pts:
                        cv2.circle(frame, p, 7, color, -1)

            if popup:
                if neck is not None:
                    last_seen = now
                good_since = (good_since or now) if status == "good" else None
                fixed = good_since is not None and now - good_since >= 1.5
                if fixed or now - last_seen > 5:  # corrected, or left the frame
                    close_popup()
                    popup, good_since = False, None
                    print(f"[{time.strftime('%H:%M:%S')}] popup closed: {'corrected' if fixed else 'nobody in view'}")
                else:
                    show_popup(frame, neck, baseline + args.slack * 0.6, baseline + args.slack, popup_first)
                    popup_first = False

            if args.preview:
                label = status if neck is None else f"{status}  neck {neck:.0f} deg"
                if baseline is not None:
                    label += f"  (baseline {baseline:.0f})"
                cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cv2.imshow("Posture coach (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            elif now - last_print > 10:
                print(f"[{time.strftime('%H:%M:%S')}] {status}" + ("" if neck is None else f"  neck {neck:.0f} deg"))
                last_print = now
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()


if __name__ == "__main__":
    main()
