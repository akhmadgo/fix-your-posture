"""Save one annotated photo to check tracking: python snapshot.py [camera]"""
import os, sys, time
import cv2
import posture_coach as p

cam = int(sys.argv[1]) if len(sys.argv) > 1 else 1
p.ensure_model()
lmk = p.vision.PoseLandmarker.create_from_options(p.vision.PoseLandmarkerOptions(
    base_options=p.mp_python.BaseOptions(model_asset_path=p.MODEL_PATH),
    running_mode=p.vision.RunningMode.IMAGE, num_poses=1))
cap = cv2.VideoCapture(cam)
frame, t = None, time.time()
while time.time() - t < 4:  # let exposure settle
    ok, f = cap.read()
    if ok:
        frame = f
    else:
        time.sleep(0.1)
cap.release()
if frame is None:
    sys.exit(f"No frames from camera {cam}")
h, w = frame.shape[:2]
res = lmk.detect(p.mp.Image(image_format=p.mp.ImageFormat.SRGB,
                            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
text = "no person detected"
if res.pose_landmarks:
    lm = res.pose_landmarks[0]
    ids = p.pick_side(lm)
    pts = [(int(lm[i].x * w), int(lm[i].y * h)) for i in ids]
    text = f"neck {p.angle_from_vertical(pts[0], pts[1]):.0f} deg"
    for a, b in zip(pts, pts[1:]):
        cv2.line(frame, a, b, (80, 180, 80), 4)
    for name, i, pt in zip(("ear", "shoulder", "hip"), ids, pts):
        cv2.circle(frame, pt, 9, (80, 180, 80), -1)
        cv2.putText(frame, name, (pt[0] + 14, pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        print(f"{name}: {pt} visibility {lm[i].visibility:.2f}")
    print(f"left/right shoulder gap: {abs(lm[p.L_SH].x - lm[p.R_SH].x) * w:.0f}px of {w}")
    print(f"left/right ear gap: {abs(lm[p.L_EAR].x - lm[p.R_EAR].x) * w:.0f}px")
cv2.putText(frame, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snapshot.jpg")
if not cv2.imwrite(out, frame):
    sys.exit("Could not save photo")
os.chmod(out, 0o600)
print(text, "->", out)
