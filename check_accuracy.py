#!/usr/bin/env python3
"""
Guided accuracy check (about 70 seconds). A window walks you through known
postures, then reports:
  - your real upright and slouched neck angles, and how noisy the reading is
  - whether the coach's green / slouching zones match what you actually did
  - how far you tip your head down to see your screen (screen height check)
  - how far your upper body leans relative to your hips, if your hip is in view
  - how much of the time you lean on your chair backrest
  - elbow angle, whether your arms reach forward, forearm level, and (after you
    click your desk edge) eye and elbow height above the desk and your distance
    from it, with the ideal ranges
It starts with a framing step: move the phone until ear, shoulder and hip show,
then asks you to click the front edge of your desk (or press s to skip).

Usage:
    python check_accuracy.py --camera 1 [--baseline 20 --slack 6]

Only numbers are saved (accuracy_report.json). No images or video.
"""
import argparse
import json
import math
import os
import statistics
import time

import cv2
import numpy as np

import posture_coach as pc

L_EYE_OUTER, R_EYE_OUTER = 3, 6
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 13, 14, 15, 16
FOREARM_CM = 26  # typical adult elbow-to-wrist length, used as the ruler for cm estimates
SETTLE = 3  # seconds ignored at the start of each step while you move

STEPS = [
    ("upright", "Sit tall, look straight ahead (not at the screen)", 12),
    ("screen", "Stay tall, look at the middle of your screen", 12),
    ("slouch", "Slouch the way you usually do", 12),
    ("upright2", "Sit tall again, look straight ahead", 10),
    ("lean_back", "Sit back against your chair backrest", 10),
    ("work", "Work normally on your screen", 20),
]


def measure(lm, w, h, desk=None):
    """Neck, head pitch, trunk, arms and desk distances for one frame, or None if implausible."""
    e_i, s_i, _ = pc.pick_side(lm)
    eye_i = L_EYE_OUTER if e_i == pc.L_EAR else R_EYE_OUTER
    ear = (lm[e_i].x * w, lm[e_i].y * h)
    sh = (lm[s_i].x * w, lm[s_i].y * h)
    eye = (lm[eye_i].x * w, lm[eye_i].y * h)
    neck = pc.angle_from_vertical(ear, sh)
    if min(lm[e_i].visibility, lm[s_i].visibility) <= 0.7 or ear[1] >= sh[1] or neck > pc.MAX_NECK:
        return None
    # Ear -> eye corner line vs horizontal: positive means the head is tipped down.
    pitch = math.degrees(math.atan2(eye[1] - ear[1], max(abs(eye[0] - ear[0]), 1e-6)))
    ear_sh = math.dist(ear, sh)
    sh_gap = abs(lm[pc.L_SH].x - lm[pc.R_SH].x) * w
    hip_i = pc.L_HIP if e_i == pc.L_EAR else pc.R_HIP
    hip = (lm[hip_i].x * w, lm[hip_i].y * h)
    trunk = None
    if lm[hip_i].visibility > 0.7 and 0 <= hip[1] <= h:
        facing = 1 if ear[0] >= sh[0] else -1  # the way the face points in the image
        # Shoulder ahead of hip (+) or behind it (-), in degrees from straight up
        trunk = math.degrees(math.atan2((sh[0] - hip[0]) * facing, max(hip[1] - sh[1], 1e-6)))
    pts = [eye, ear, sh] + ([hip] if trunk is not None else [])
    facing = 1 if ear[0] >= sh[0] else -1
    m = {"neck": neck, "pitch": pitch, "trunk": trunk, "side_ratio": sh_gap / max(ear_sh, 1e-6),
         "elbow_angle": None, "upper_arm": None, "forearm": None, "forearm_px": None,
         "eye_above_desk_px": None, "elbow_above_desk_px": None, "hip_to_desk_px": None}
    el_i, wr_i = (L_ELBOW, L_WRIST) if e_i == pc.L_EAR else (R_ELBOW, R_WRIST)
    arm = []
    if min(lm[el_i].visibility, lm[wr_i].visibility) > 0.6:
        el = (lm[el_i].x * w, lm[el_i].y * h)
        wr = (lm[wr_i].x * w, lm[wr_i].y * h)
        a = math.atan2(sh[1] - el[1], sh[0] - el[0]) - math.atan2(wr[1] - el[1], wr[0] - el[0])
        m["elbow_angle"] = abs(math.degrees((a + math.pi) % (2 * math.pi) - math.pi))
        m["upper_arm"] = math.degrees(math.atan2((el[0] - sh[0]) * facing, max(el[1] - sh[1], 1e-6)))  # + = elbow ahead of shoulder
        m["forearm"] = math.degrees(math.atan2(el[1] - wr[1], max(abs(wr[0] - el[0]), 1e-6)))  # + = wrist above elbow
        m["forearm_px"] = math.dist(el, wr)
        arm = [el, wr]
        if desk:
            m["elbow_above_desk_px"] = desk[1] - el[1]
    if desk:
        m["eye_above_desk_px"] = desk[1] - eye[1]
        if trunk is not None:
            m["hip_to_desk_px"] = (desk[0] - hip[0]) * facing
    m["pts"] = [tuple(map(int, p)) for p in pts]
    m["arm_pts"] = [tuple(map(int, p)) for p in ([sh] + arm if arm else [])]
    return m


def framing(lm, w, h):
    """What's missing from the shot, or '' when ear, shoulder and hip are all in view."""
    e_i, s_i, hip_i = pc.pick_side(lm)
    missing = []
    for name, i in (("ear", e_i), ("shoulder", s_i), ("hip", hip_i)):
        x, y = lm[i].x * w, lm[i].y * h
        if lm[i].visibility < 0.7 or not (0.03 * w < x < 0.97 * w and 0.03 * h < y < 0.97 * h):
            missing.append(name)
    return ", ".join(missing)


def med(xs):
    return round(statistics.median(xs), 1) if xs else None


def sd(xs):
    return round(statistics.pstdev(xs), 1) if len(xs) > 1 else None


def workstation(data):
    """Arms, desk and screen-height numbers from the 'work' step, with ideal ranges."""
    frames = data["work"] or data["screen"]
    col = lambda k: [f[k] for f in frames if f.get(k) is not None]
    forearm_px = [f["forearm_px"] for v in data.values() for f in v if f.get("forearm_px")]
    cm = FOREARM_CM / statistics.median(forearm_px) if forearm_px else None
    to_cm = lambda k: med([x * cm for x in col(k)]) if cm and col(k) else None
    w = {
        "arms_seen_pct": round(100 * len(col("elbow_angle")) / len(frames)) if frames else 0,
        "elbow_angle": med(col("elbow_angle")),
        "upper_arm_forward": med(col("upper_arm")),
        "forearm_tilt": med(col("forearm")),
        "eye_above_desk_cm": to_cm("eye_above_desk_px"),
        "elbow_above_desk_cm": to_cm("elbow_above_desk_px"),
        "hip_joint_to_desk_edge_cm": to_cm("hip_to_desk_px"),
        "cm_note": f"approximate: scaled from your forearm, assumed {FOREARM_CM} cm",
    }
    tips = []
    if w["elbow_angle"] is not None:
        if w["elbow_angle"] < 85:
            tips.append("Elbows closed below 90 deg: keyboard too high or too close; lower it or raise your chair.")
        elif w["elbow_angle"] > 120:
            tips.append("Elbows open past 120 deg: you're reaching; bring the keyboard closer or sit closer.")
    if w["upper_arm_forward"] is not None and w["upper_arm_forward"] > 20:
        tips.append("Upper arm reaching forward: sit closer to the desk so elbows rest by your sides.")
    if w["forearm_tilt"] is not None:
        if w["forearm_tilt"] > 15:
            tips.append("Wrists well above elbows: desk or keyboard too high; raise the chair (feet supported).")
        elif w["forearm_tilt"] < -20:
            tips.append("Wrists well below elbows: desk too low, or you're leaning forward onto it.")
    if w["elbow_above_desk_cm"] is not None:
        if w["elbow_above_desk_cm"] < -2:
            tips.append("Desk surface is above your elbows: raise the chair or lower the desk.")
        elif w["elbow_above_desk_cm"] > 10:
            tips.append("Desk surface is far below your elbows: you'll hunch to type; raise the desk or lower the chair.")
    if w["eye_above_desk_cm"] is not None:
        tips.append(f"Put the top of your screen about {w['eye_above_desk_cm']:.0f} cm above the desk (your eye height).")
    w["tips"] = tips
    w["ideal"] = {
        "elbow_angle": "90-110 deg, upper arm hanging by your side (forward 0-20 deg)",
        "forearm_tilt": "about level, wrists straight (-10 to +10 deg)",
        "desk_height": "desk or keyboard at elbow height or 0-5 cm below",
        "screen": "top of screen at or slightly below eye level, about an arm's length (50-75 cm) away",
        "stomach_to_desk": "close enough that elbows stay by your sides; a common rule is a fist's width (~10 cm)",
    }
    return w


def backrest(trunk):
    """How much of the 'work' step you spent leaning on the backrest, from your own lean-back angle."""
    up = med(trunk["upright"] + trunk["upright2"])
    back = med(trunk["lean_back"])
    work = trunk["work"]
    out = {"upright_lean": up, "against_backrest_lean": back}
    if up is None or back is None or not work:
        out["note"] = "hip not in view, so this can't be measured"
        return out
    gap = up - back
    out["difference_deg"] = round(gap, 1)
    if gap < 3:
        out["note"] = "sitting back barely changed your lean, so this can't tell the two apart reliably"
        return out
    mid = (up + back) / 2
    out["work_on_backrest_pct"] = round(100 * sum(1 for t in work if t < mid) / len(work))
    out["work_hunched_forward_pct"] = round(100 * sum(1 for t in work if t > up + gap / 2) / len(work))
    out["ideal"] = "leaning back on a backrest that supports your lower back, about 100-110 deg between back and thighs"
    return out


def analyse(data, baseline, slack):
    up = data["upright"] + data["upright2"]
    out = {"frames": {k: len(v) for k, v in data.items()}}
    if len(up) < 10 or len(data["slouch"]) < 10:
        out["error"] = "Not enough clear frames. Check you are side-on and in view, then retry."
        return out
    neck = {k: [f["neck"] for f in v] for k, v in data.items()}
    pitch = {k: [f["pitch"] for f in v] for k, v in data.items()}
    upright, slouch = med(neck["upright"] + neck["upright2"]), med(neck["slouch"])
    noise = max(sd(neck["upright"]) or 0, sd(neck["upright2"]) or 0)
    sep = round(slouch - upright, 1)

    green_max, slouch_min = baseline + slack * 0.6, baseline + slack
    zone = lambda xs, f: round(100 * sum(map(f, xs)) / len(xs)) if xs else None
    out["neck"] = {
        "upright": upright, "upright_repeat_gap": round(abs(med(neck["upright"]) - med(neck["upright2"])), 1),
        "slouch": slouch, "screen": med(neck["screen"]), "work": med(neck["work"]),
        "noise_sd": noise, "separation": sep,
    }
    out["current_settings"] = {
        "baseline": baseline, "slack": slack, "green_up_to": round(green_max, 1), "slouching_above": round(slouch_min, 1),
        "upright_shown_green_pct": zone(neck["upright"] + neck["upright2"], lambda x: x <= green_max),
        "slouch_caught_pct": zone(neck["slouch"], lambda x: x > slouch_min),
        "work_flagged_pct": zone(neck["work"], lambda x: x > slouch_min),
    }
    # Trigger halfway between your upright and slouch, but well clear of the jitter.
    trigger = max(upright + sep / 2, upright + 3 * noise, upright + 4)
    rec_slack = round(trigger - upright, 1)
    out["recommended"] = {
        "baseline": upright, "slack": rec_slack,
        "upright_shown_green_pct": zone(neck["upright"] + neck["upright2"], lambda x: x <= upright + rec_slack * 0.6),
        "slouch_caught_pct": zone(neck["slouch"], lambda x: x > trigger),
    }
    # Rough clinical reference: craniovertebral angle ~= 90 - neck angle (shoulder point, not C7).
    out["approx_cva"] = {"upright": round(90 - upright, 1), "slouch": round(90 - slouch, 1),
                         "note": "forward head posture is usually CVA below ~50 deg; shoulder landmark is not C7, so treat as approximate"}
    trunk = {k: [f["trunk"] for f in v if f["trunk"] is not None] for k, v in data.items()}
    out["trunk_lean"] = {k: med(v) for k, v in trunk.items()}
    out["trunk_lean"]["hip_seen_pct"] = round(100 * sum(map(len, trunk.values())) / max(sum(map(len, data.values())), 1))
    out["trunk_lean"]["note"] = "shoulder ahead of hip (+) or behind it (-), degrees from vertical"
    out["workstation"] = workstation(data)
    out["chair_backrest"] = backrest(trunk)
    side = med([f["side_ratio"] for v in data.values() for f in v])
    out["camera_side_on"] = {"shoulder_gap_ratio": side, "ok": side is not None and side < 0.5}
    neutral = med(pitch["upright"] + pitch["upright2"])
    drop_screen = round(med(pitch["screen"]) - neutral, 1) if pitch["screen"] else None
    drop_work = round(med(pitch["work"]) - neutral, 1) if pitch["work"] else None
    out["head_tilt_to_screen"] = {
        "neutral_pitch": neutral, "screen_drop_deg": drop_screen, "work_drop_deg": drop_work,
        "pitch_noise_sd": max(sd(pitch["upright"]) or 0, sd(pitch["upright2"]) or 0),
    }
    return out


def main():
    ap = argparse.ArgumentParser(description="Guided posture accuracy check")
    ap.add_argument("--camera", type=int, default=1)
    ap.add_argument("--baseline", type=float, default=20, help="the coach's current baseline")
    ap.add_argument("--slack", type=float, default=6, help="the coach's current slack")
    ap.add_argument("--speed", type=float, default=1, help=argparse.SUPPRESS)  # tests only
    ap.add_argument("--desk", help=argparse.SUPPRESS)  # tests only: "x,y" in camera pixels
    ap.add_argument("--out", help="where to save the report (default: accuracy_report.json next to this script)")
    args = ap.parse_args()

    pc.ensure_model()
    landmarker = pc.vision.PoseLandmarker.create_from_options(pc.vision.PoseLandmarkerOptions(
        base_options=pc.mp_python.BaseOptions(model_asset_path=pc.MODEL_PATH),
        running_mode=pc.vision.RunningMode.VIDEO, num_poses=1))
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Couldn't open camera {args.camera}")
    win = "Posture check"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    first = True
    data = {k: [] for k, _, _ in STEPS}
    pc.notify("Posture check", "Follow the steps in the camera window (about 70 seconds)")
    try:
        good_since, t0 = None, time.monotonic()
        while time.monotonic() - t0 < 90 / args.speed:  # framing: adjust the tripod until all three show
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            h, w = frame.shape[:2]
            res = landmarker.detect_for_video(
                pc.mp.Image(image_format=pc.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                int(time.monotonic() * 1000))
            missing = framing(res.pose_landmarks[0], w, h) if res.pose_landmarks else "you"
            now = time.monotonic()
            good_since = (good_since or now) if not missing else None
            img = cv2.resize(frame, (800, int(h * 800 / w)))
            if res.pose_landmarks:
                lm = res.pose_landmarks[0]
                for i in pc.pick_side(lm):
                    p = (int(lm[i].x * 800), int(lm[i].y * img.shape[0]))
                    cv2.circle(img, p, 7, (80, 180, 80) if lm[i].visibility >= 0.7 else (40, 40, 230), -1)
            cv2.rectangle(img, (0, 0), (800, 110), (30, 30, 30), -1)
            cv2.putText(img, "Framing: ear, shoulder and hip in view, side-on", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            msg = f"can't see: {missing} - move the phone back or lower" if missing else "good - starting..."
            cv2.putText(img, msg + "   (s = skip)", (16, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255) if missing else (80, 180, 80), 2)
            cv2.imshow(win, img)
            if first:
                cv2.moveWindow(win, 40, 60)
                cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
                first = False
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                raise KeyboardInterrupt
            if key == ord("s") or (good_since and now - good_since > 3 / args.speed):
                break
        desk = tuple(map(float, args.desk.split(","))) if args.desk else None
        clicked = {}
        cv2.setMouseCallback(win, lambda ev, x, y, *_: clicked.update(p=(x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
        t0 = time.monotonic()
        while desk is None and time.monotonic() - t0 < 60 / args.speed:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            h, w = frame.shape[:2]
            img = cv2.resize(frame, (800, int(h * 800 / w)))
            cv2.rectangle(img, (0, 0), (800, 110), (30, 30, 30), -1)
            cv2.putText(img, "Click the front top edge of your desk", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            cv2.putText(img, "(the edge nearest your stomach)   s = skip", (16, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
            cv2.imshow(win, img)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                raise KeyboardInterrupt
            if "p" in clicked and clicked["p"][1] > 110:
                desk = (clicked["p"][0] * w / 800, clicked["p"][1] * w / 800)
            if key == ord("s"):
                break
        for n, (key, text, secs) in enumerate(STEPS, 1):
            secs /= args.speed
            start = time.monotonic()
            while (left := secs - (time.monotonic() - start)) > 0:
                ok, frame = cap.read()
                if not ok:
                    time.sleep(0.05)
                    continue
                now = time.monotonic()
                h, w = frame.shape[:2]
                res = landmarker.detect_for_video(
                    pc.mp.Image(image_format=pc.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                    int(now * 1000))
                m = measure(res.pose_landmarks[0], w, h, desk) if res.pose_landmarks else None
                settling = now - start < SETTLE / args.speed
                if m and not settling:
                    data[key].append({k: v for k, v in m.items() if not k.endswith("pts")})
                img = cv2.resize(frame, (800, int(h * 800 / w)))
                sx = 800 / w
                if m:
                    pts = [(int(x * sx), int(y * sx)) for x, y in m["pts"]]
                    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, (255, 200, 0), 3)
                    for p in pts:
                        cv2.circle(img, p, 6, (255, 200, 0), -1)
                    arm = [(int(x * sx), int(y * sx)) for x, y in m["arm_pts"]]
                    if arm:
                        cv2.polylines(img, [np.array(arm, dtype=np.int32)], False, (200, 120, 255), 3)
                if desk:
                    d = (int(desk[0] * sx), int(desk[1] * sx))
                    cv2.line(img, (d[0] - 40, d[1]), (d[0] + 40, d[1]), (255, 255, 255), 3)
                cv2.rectangle(img, (0, 0), (800, 110), (30, 30, 30), -1)
                cv2.putText(img, f"Step {n}/{len(STEPS)}: {text}", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
                status = "get ready..." if settling else f"recording  {int(left) + 1}s"
                if not m:
                    status += "   (can't see you clearly)"
                cv2.putText(img, status, (16, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)
                cv2.imshow(win, img)
                if first:
                    cv2.moveWindow(win, 40, 60)
                    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
                    first = False
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt
    except KeyboardInterrupt:
        print("Stopped early.")
    finally:
        cap.release()
        cv2.destroyWindow(win)
        cv2.waitKey(1)
        landmarker.close()

    report = analyse(data, args.baseline, args.slack)
    path = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "accuracy_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    pc.notify("Posture check", "Done. Results are ready.")


if __name__ == "__main__":
    main()
