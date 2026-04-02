#!/usr/bin/env python3
"""Guided curl ratio diagnostic — prompts you for each gesture."""
import time, cv2, mediapipe as mp, os, urllib.request
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
if not os.path.isfile(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

def dist(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5

def curl(lm, mcp, pip, dip, tip):
    s = dist(lm[mcp], lm[tip])
    c = dist(lm[mcp], lm[pip]) + dist(lm[pip], lm[dip]) + dist(lm[dip], lm[tip])
    return s / c if c > 1e-9 else 0.0

def thumb_curl(lm):
    s = dist(lm[1], lm[4])
    c = dist(lm[1], lm[2]) + dist(lm[2], lm[3]) + dist(lm[3], lm[4])
    return s / c if c > 1e-9 else 0.0

opts = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.IMAGE, num_hands=1,
    min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5)
det = HandLandmarker.create_from_options(opts)

cam = cv2.VideoCapture(0)
time.sleep(1)

GESTURES = ["ROCK", "PAPER", "SCISSORS"]
SECONDS_PER_GESTURE = 8
all_data = {}

for gesture in GESTURES:
    print(f"\n{'='*60}")
    print(f"  GET READY: Show {gesture} in different angles")
    print(f"  Starting in 3 seconds...")
    print(f"{'='*60}")

    # Countdown on screen
    for countdown in range(3, 0, -1):
        t0 = time.time()
        while time.time() - t0 < 1:
            ok, frame = cam.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            cv2.putText(frame, f"Next: {gesture}", (w//2 - 150, h//2 - 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
            cv2.putText(frame, str(countdown), (w//2 - 30, h//2 + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 255), 5)
            cv2.imshow("curl_debug", frame)
            cv2.waitKey(1)

    print(f"\n  >>> NOW: Show {gesture}! Rotate your hand slowly. ({SECONDS_PER_GESTURE}s)")
    print(f"  {'thumb':>7} {'index':>7} {'middle':>7} {'ring':>7} {'pinky':>7}")

    samples = []
    t_start = time.time()
    while time.time() - t_start < SECONDS_PER_GESTURE:
        ok, frame = cam.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        remaining = SECONDS_PER_GESTURE - (time.time() - t_start)
        h, w = frame.shape[:2]

        if not r.hand_landmarks:
            cv2.putText(frame, f"{gesture} - No hand detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.putText(frame, f"{remaining:.0f}s left", (w - 120, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("curl_debug", frame)
            cv2.waitKey(1)
            continue

        lm = [(l.x, l.y, l.z) for l in r.hand_landmarks[0]]
        t = thumb_curl(lm)
        i = curl(lm, 5, 6, 7, 8)
        m = curl(lm, 9, 10, 11, 12)
        ri = curl(lm, 13, 14, 15, 16)
        p = curl(lm, 17, 18, 19, 20)
        samples.append((t, i, m, ri, p))

        print(f"  {t:5.3f}   {i:5.3f}   {m:5.3f}   {ri:5.3f}   {p:5.3f}")

        # Show on frame
        cv2.putText(frame, f"{gesture} - rotate slowly!", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"{remaining:.0f}s left", (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, f"T:{t:.2f} I:{i:.2f} M:{m:.2f} R:{ri:.2f} P:{p:.2f}",
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("curl_debug", frame)
        cv2.waitKey(1)

    all_data[gesture] = samples

cam.release()
det.close()
cv2.destroyAllWindows()

# Print summary
print(f"\n\n{'='*60}")
print(f"  SUMMARY — curl ratio ranges per gesture")
print(f"{'='*60}")
for gesture, samples in all_data.items():
    if not samples:
        print(f"\n  {gesture}: no samples collected!")
        continue
    print(f"\n  {gesture} ({len(samples)} samples):")
    names = ["thumb", "index", "middle", "ring", "pinky"]
    for fi in range(5):
        vals = [s[fi] for s in samples]
        lo, hi, avg = min(vals), max(vals), sum(vals) / len(vals)
        print(f"    {names[fi]:>7}: min={lo:.3f}  max={hi:.3f}  avg={avg:.3f}")
print(f"\n{'='*60}")
print("Done! Paste this output so we can set the right thresholds.")
