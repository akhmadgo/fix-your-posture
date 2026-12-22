#!/usr/bin/env python3
"""
Progress report from the coach's daily logs (run the coach with --trace "logs/%Y-%m-%d.csv").

    python report.py            # every day in logs/
    python report.py --json     # same, machine-readable

Per day: time at the desk, % of that time in good posture, median neck angle,
pings per hour, and how long it takes you to correct after a ping. Numbers
only; it never opens the photos.
"""
import argparse
import csv
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def day_stats(path):
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            if len(r) == 5:
                rows.append((float(r[0]), r[1], float(r[2]) if r[2] else None, r[3] == "1", r[4]))
    if not rows:
        return None
    rows.sort()
    seen = [r for r in rows if r[2] is not None]
    # Time at the desk: gaps between consecutive seen frames, ignoring breaks over 5 s.
    desk = sum(b[0] - a[0] for a, b in zip(seen, seen[1:]) if b[0] - a[0] <= 5)
    good = sum(b[0] - a[0] for a, b in zip(seen, seen[1:]) if b[0] - a[0] <= 5 and a[1] in ("good", "drifting"))
    nudges = [r[0] for r in rows if r[4] == "nudge"]
    closes = [r[0] for r in rows if r[4] == "close"]
    fix_times = []
    for n in nudges:
        later = [c for c in closes if c > n]
        if later:
            fix_times.append(later[0] - n)
    hours = desk / 3600
    return {
        "desk_minutes": round(desk / 60, 1),
        "good_posture_pct": round(100 * good / desk) if desk else None,
        "median_neck_deg": round(statistics.median(r[2] for r in seen), 1) if seen else None,
        "pings": len(nudges),
        "pings_per_hour": round(len(nudges) / hours, 1) if hours > 0.05 else None,
        "median_seconds_to_correct": round(statistics.median(fix_times), 1) if fix_times else None,
    }


def main():
    ap = argparse.ArgumentParser(description="Posture progress from the coach's daily logs")
    ap.add_argument("--logs", default=os.path.join(HERE, "logs"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    days = {}
    for path in sorted(glob.glob(os.path.join(args.logs, "*.csv"))):
        s = day_stats(path)
        if s:
            days[os.path.splitext(os.path.basename(path))[0]] = s
    if args.json:
        print(json.dumps(days, indent=2))
        return
    if not days:
        print(f"No logs in {args.logs}. Run the coach with --trace \"logs/%Y-%m-%d.csv\".")
        return
    cols = ["desk_minutes", "good_posture_pct", "median_neck_deg", "pings", "pings_per_hour", "median_seconds_to_correct"]
    heads = ["day", "desk min", "good %", "neck deg", "pings", "pings/hr", "sec to fix"]
    print("  ".join(f"{h:>10}" for h in heads))
    for day, s in days.items():
        print("  ".join([f"{day:>10}"] + [f"{'-' if s[c] is None else s[c]:>10}" for c in cols]))
    print("\nImproving looks like: good % up, neck deg and pings/hr down, sec to fix down.")


if __name__ == "__main__":
    main()
