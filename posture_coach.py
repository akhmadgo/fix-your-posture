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

MAX_NECK = 60  # degrees; anything steeper is a false detection or you're out of your seat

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
    """Fixed-size live view; a bar shrinks as the neck angle returns from limit to target."""
    left = 1.0 if neck is None else min(max((neck - target) / max(limit - target, 1e-6), 0.0), 1.0)
    h, w = frame.shape[:2]
    img = cv2.resize(frame, (800, int(h * 800 / w)))
    color = (40, 40, 230) if left >= 1 else (0, 165, 255) if left > 0 else (80, 180, 80)
    text = "Sit tall" if left >= 1 else "Keep going" if left > 0 else "Good form"
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), color, 12)
    cv2.putText(img, text, (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    if neck is not None:
        cv2.putText(img, f"neck {neck:.0f} deg", (24, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    bar_y = img.shape[0] - 40
    cv2.rectangle(img, (24, bar_y), (776, bar_y + 16), (60, 60, 60), -1)
    cv2.rectangle(img, (24, bar_y), (24 + int(752 * left), bar_y + 16), color, -1)
    if first:
        cv2.namedWindow(POPUP, cv2.WINDOW_AUTOSIZE)
    cv2.imshow(POPUP, img)
    if first:
        cv2.moveWindow(POPUP, 40, 60)
        cv2.setWindowProperty(POPUP, cv2.WND_PROP_TOPMOST, 1)
    cv2.waitKey(1)


def save_capture(folder, frame, kind, neck):
    """Save one annotated photo to folder/YYYY-MM-DD/HHMMSS_kind_neckN.jpg, private to this user."""
    day = os.path.join(folder, time.strftime("%Y-%m-%d"))
    os.makedirs(day, mode=0o700, exist_ok=True)
    h, w = frame.shape[:2]
    img = cv2.resize(frame, (960, int(h * 960 / w)))
    label = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {kind}" + ("" if neck is None else f"  neck {neck:.0f} deg")
    cv2.putText(img, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    path = os.path.join(day, f"{time.strftime('%H%M%S')}_{kind}" + ("" if neck is None else f"_neck{neck:.0f}") + ".jpg")
    if cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 80]):
        os.chmod(path, 0o600)
        print(f"[{time.strftime('%H:%M:%S')}] saved {path}")


def close_popup():
    cv2.destroyWindow(POPUP)
    cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser(description="Side-view posture coach")
    ap.add_argument("--camera", type=int, default=0, help="camera index (see --list-cameras)")
    ap.add_argument("--list-cameras", action="store_true")
    ap.add_argument("--preview", action="store_true", help="show a window with the tracking overlay")
    ap.add_argument("--popup", action="store_true", help="on each nudge, also show a live view until you sit up")
    ap.add_argument("--linger", type=float, default=8, help="seconds the popup stays after you sit up")
    ap.add_argument("--escalate", type=float, default=10,
                    help="seconds after the notification, still slouching, before the camera popup opens (0 = both at once)")
    ap.add_argument("--slack", type=float, default=12, help="degrees past your baseline that count as slouching")
    ap.add_argument("--hold", type=float, default=60, help="seconds of slouching before a nudge")
    ap.add_argument("--cooldown", type=float, default=300, help="min seconds between nudges")
    ap.add_argument("--calibrate", type=float, default=8, help="seconds to sit up straight at start")
    ap.add_argument("--baseline", type=float, help="known upright neck angle in degrees; skips calibration")
    ap.add_argument("--break-after", type=float, default=45, help="minutes of sitting before a break reminder (0 = off)")
    ap.add_argument("--break-min", type=float, default=2, help="minutes out of view that count as a break")
    ap.add_argument("--break-repeat", type=float, default=10, help="minutes between break reminders until you take one")
    ap.add_argument("--captures", help="folder for posture photos: one on each ping (bad), one when you correct (good), plus regular samples")
    ap.add_argument("--sample-every", type=float, default=15, help="minutes between regular sample photos (with --captures; 0 = off)")
    ap.add_argument("--trace", help="write every decision (time, status, angle, popup, event) to this CSV file")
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
    nudged_at = None  # when this slouch got its notification; cleared once you sit up
    last_nudge = 0.0
    popup = False
    good_since = None
    last_seen = 0.0
    last_print = 0.0
    trace_path = time.strftime(args.trace) if args.trace else None  # e.g. logs/%Y-%m-%d.csv
    if trace_path and os.path.dirname(trace_path):
        os.makedirs(os.path.dirname(trace_path), exist_ok=True)
    trace = open(trace_path, "a", buffering=1) if trace_path else None
    last_sample = time.monotonic()
    sitting_since, last_break_nudge = None, None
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
                if popup and not args.preview:
                    cv2.waitKey(1)  # let macOS draw the popup between analysed frames
                continue
            last_frame = now
            event = ""
            capture = None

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

                raw = angle_from_vertical(ear, sh)
                # Skip shapes that can't be a seated person (empty chair, walking past, reaching)
                plausible = (min(lm[e_i].visibility, lm[s_i].visibility) > 0.7
                             and ear[1] < sh[1] and raw <= MAX_NECK)
                if not plausible:
                    smooth = None
                else:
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
                            # Stage 1: a gentle notification. Stage 2: if you're still slouching
                            # `escalate` seconds later, open the camera popup so you can see it.
                            if (nudged_at is None and not popup and now - bad_since >= args.hold
                                    and now - last_nudge >= args.cooldown):
                                secs = int(now - bad_since)
                                took = f"{secs // 60} min" if secs >= 60 else f"{secs}s"
                                notify("Sit tall", f"Head's been forward for {took}. Tuck your chin back.")
                                event = "nudge"
                                capture = "bad"
                                last_nudge = nudged_at = now
                            if (args.popup and not popup and nudged_at is not None
                                    and now - nudged_at >= args.escalate):
                                popup = True
                                popup_first = True
                                event = event or "popup"
                                print(f"[{time.strftime('%H:%M:%S')}] still slouching {args.escalate:.0f}s after the nudge: showing the camera")
                        elif neck > baseline + args.slack * 0.6:
                            status = "drifting"
                        else:
                            status = "good"
                            bad_since = nudged_at = None

                if (args.captures and neck is not None and args.sample_every > 0
                        and now - last_sample >= args.sample_every * 60 and capture is None):
                    capture, last_sample = "sample_" + status, now
                if (args.preview or popup or capture) and neck is not None:
                    color = {"good": (80, 180, 80), "drifting": (0, 165, 255)}.get(status, (40, 40, 230))
                    pts = [tuple(map(int, p)) for p in (ear, sh, hip)]
                    cv2.polylines(frame, [np.array(pts, dtype=np.int32)], False, color, 3)
                    for p in pts:
                        cv2.circle(frame, p, 7, color, -1)

            if capture and args.captures:
                save_capture(args.captures, frame, capture, neck)

            if neck is not None and args.break_after > 0:
                if sitting_since is None or now - last_seen >= args.break_min * 60:  # back from a break
                    sitting_since, last_break_nudge = now, None
                sat = now - sitting_since
                if sat >= args.break_after * 60 and (
                        last_break_nudge is None or now - last_break_nudge >= args.break_repeat * 60):
                    notify("Take a break", f"You've been sitting for {int(sat // 60)} min. "
                                           f"Stand up and move for {args.break_min:.0f} min.")
                    last_break_nudge = now
                    event = event or "break"

            if neck is not None:
                last_seen = now
            elif now - last_seen > 5:
                bad_since = nudged_at = None  # away from the desk: start the slouch timer fresh on return

            if popup:
                # Countdown starts at the first green frame and only restarts if you slouch again;
                # flickering between green and orange right at the line doesn't reset it.
                if status == "slouching":
                    good_since = None
                elif status == "good":
                    good_since = good_since or now
                fixed = good_since is not None and now - good_since >= args.linger
                if fixed or now - last_seen > 5:  # corrected, or left the frame
                    close_popup()
                    popup, good_since = False, None
                    event = "close"
                    if fixed and args.captures:
                        save_capture(args.captures, frame, "good", neck)
                    print(f"[{time.strftime('%H:%M:%S')}] popup closed: {'corrected' if fixed else 'nobody in view'}")
                else:
                    show_popup(frame, neck, baseline + args.slack * 0.6, baseline + args.slack, popup_first)
                    popup_first = False

            if trace:
                trace.write(f"{time.time():.3f},{status},{'' if neck is None else f'{neck:.1f}'},{int(popup)},{event}\n")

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
        if trace:
            trace.close()


if __name__ == "__main__":
    main()
