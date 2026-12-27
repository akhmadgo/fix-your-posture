#!/usr/bin/env python3
"""
End-to-end check of the running coach with you in front of the camera.

Start the coach with --trace, then run this. A guide window walks you through
five situations and afterwards scores what the coach actually did in each:

    python posture_coach.py --camera 1 --popup ... --trace trace.csv
    python verify_coach.py --trace trace.csv --hold 10 --escalate 10 --linger 8

Only numbers are saved (verify_report.json). No images or video.
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

STEPS = [
    ("correct", "Sit correctly: back on the chair, ear over shoulder", 20),
    ("forward", "Push your head forward like your usual slouch, and hold it", 20),
    ("fix", "Sit correctly again and hold it", 15),
    ("away", "Stand up and step out of view", 15),
    ("back", "Sit back down correctly", 12),
]
GOOD = ("good", "drifting")


def guide(steps, speed=1.0, show=True):
    """Show instructions; return [(key, start, end)] in wall-clock seconds."""
    win = "Coach test (space to start, q to stop)"
    canvas = lambda: np.full((220, 760, 3), 30, np.uint8)
    put = lambda img, text, y, color=(255, 255, 255), size=0.7: cv2.putText(
        img, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 2)
    if show:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        img = canvas()
        put(img, "Coach test: 5 steps, about 90 seconds", 50)
        put(img, "Follow each instruction until the timer ends.", 95)
        put(img, "Press SPACE (or click here) to start", 160, (0, 220, 255))
        cv2.imshow(win, img)
        cv2.moveWindow(win, 900, 60)
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
        clicked = {}
        cv2.setMouseCallback(win, lambda ev, *_: clicked.update(go=True) if ev == cv2.EVENT_LBUTTONDOWN else None)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 300:
            k = cv2.waitKey(50) & 0xFF
            if k == ord("q"):
                return []
            if k == ord(" ") or clicked.get("go"):
                break
    out = []
    for n, (key, text, secs) in enumerate(steps, 1):
        start = time.time()
        end = start + secs / speed
        while (left := end - time.time()) > 0:
            if show:
                img = canvas()
                put(img, f"Step {n}/{len(steps)}", 45, (0, 220, 255))
                put(img, text, 100)
                put(img, f"{int(left) + 1}s", 170, (0, 220, 255), 1.2)
                cv2.imshow(win, img)
                if cv2.waitKey(50) & 0xFF == ord("q"):
                    return out
            else:
                time.sleep(0.05)
        out.append((key, start, time.time()))
    if show:
        cv2.destroyWindow(win)
        cv2.waitKey(1)
    return out


def load_trace(path):
    rows = []
    with open(path) as f:
        for t, status, neck, popup, event in csv.reader(f):
            rows.append({"t": float(t), "status": status, "neck": float(neck) if neck else None,
                         "popup": popup == "1", "event": event})
    return rows


def score(steps, rows, hold, linger, escalate=0.0, settle=3.0):
    """Compare what the coach did in each step with what it should have done."""
    res = {}
    span = lambda s, e: [r for r in rows if s <= r["t"] < e]
    for key, start, end in steps:
        frames = span(start + settle, end)
        allf = span(start, end)
        nudges = [r["t"] - start for r in allf if r["event"] == "nudge"]
        closes = [r["t"] - start for r in allf if r["event"] == "close"]
        pct = lambda f: round(100 * sum(map(f, frames)) / len(frames)) if frames else None
        necks = sorted(r["neck"] for r in frames if r["neck"] is not None)
        st = {"frames": len(frames), "neck_median": necks[len(necks) // 2] if necks else None,
              "green_pct": pct(lambda r: r["status"] in GOOD), "slouching_pct": pct(lambda r: r["status"] == "slouching"),
              "no_person_pct": pct(lambda r: r["status"] == "no person"), "nudges_at_s": [round(x, 1) for x in nudges],
              "popup_closed_at_s": [round(x, 1) for x in closes]}
        if key == "correct":
            st["pass"] = (st["green_pct"] or 0) >= 80 and not nudges
            st["expected"] = "mostly green, no ping"
        elif key == "back":
            st["pass"] = not nudges
            st["expected"] = "no ping the moment you sit down (sitting down briefly reads as movement)"
        elif key == "forward":
            first_slouch = next((r["t"] for r in allf if r["status"] == "slouching"), None)
            delay = round(nudges[0] + start - first_slouch, 1) if nudges and first_slouch else None
            st["ping_after_slouch_s"] = delay
            opened = next((r["t"] - start for r in allf if r["popup"] and nudges and r["t"] - start >= nudges[0]), None)
            st["popup_after_ping_s"] = round(opened - nudges[0], 1) if opened is not None else None
            gap = st["popup_after_ping_s"]
            st["pass"] = (delay is not None and hold - 0.5 <= delay <= hold + 3
                          and gap is not None and escalate - 0.5 <= gap <= escalate + 2.5)
            st["expected"] = (f"notification about {hold:.0f}s after the slouch starts, "
                              f"then the camera popup about {escalate:.0f}s later" if escalate > 0 else
                              f"ping and popup about {hold:.0f}s after the slouch starts")
        elif key == "fix":
            first_good = next((r["t"] for r in allf if r["status"] == "good"), None)
            st["popup_open_for_s_after_good"] = round(closes[0] + start - first_good, 1) if closes and first_good else None
            gap = st["popup_open_for_s_after_good"]
            st["pass"] = gap is not None and linger - 0.5 <= gap <= linger + 3 and not nudges
            st["expected"] = f"popup turns green and closes about {linger:.0f}s after you sit correctly"
        elif key == "away":
            st["pass"] = not nudges and (st["no_person_pct"] or 0) >= 40
            st["expected"] = "no ping while you stand up and leave; nobody detected once you're gone"
        res[key] = st
    res["all_passed"] = all(v["pass"] for k, v in res.items() if isinstance(v, dict)) and len(steps) == len(STEPS)
    return res


def main():
    ap = argparse.ArgumentParser(description="End-to-end check of the running coach")
    ap.add_argument("--trace", required=True, help="the CSV the coach is writing with --trace")
    ap.add_argument("--hold", type=float, default=10)
    ap.add_argument("--linger", type=float, default=8)
    ap.add_argument("--escalate", type=float, default=10, help="the coach's --escalate (0 = popup with the notification)")
    args = ap.parse_args()
    # the slouch step must last long enough for the notification and then the popup
    plan = [(k, t, max(d, args.hold + args.escalate + 6) if k == "forward" else d) for k, t, d in STEPS]
    steps = guide(plan)
    time.sleep(1.5)  # let the coach write its last decisions
    report = score(steps, load_trace(args.trace), args.hold, args.linger, args.escalate)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
