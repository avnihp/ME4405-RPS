#!/usr/bin/env python3
"""
ME-4405 Mechatronics — Heuristic RPS Tester
============================================
Standalone test file using ONLY MediaPipe HandLandmarker + landmark
heuristics (no Gesture Recognizer).  Relaxed classify_gesture rules
for more forgiving real-world detection.

Usage:
    python rps_test_heuristic.py                  # Normal mode
    python rps_test_heuristic.py --test           # Logging mode
    python rps_test_heuristic.py --test --csv my_log.csv

Controls:
    q / ESC     Quit
    d           Dump debug info to terminal
    f           Freeze/unfreeze frame

  (Test mode — log ground truth):
    r           Log ground truth = ROCK
    p           Log ground truth = PAPER
    s           Log ground truth = SCISSORS
    n           Log ground truth = INVALID

  (After quitting in test mode):
    Prints accuracy summary and saves CSV with full curl ratios
    for post-hoc analysis.
"""

import argparse
import csv
import os
import time
from collections import deque
from datetime import datetime

import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)


# ─────────────────────────────────────────────────────────────────────
# MODEL AUTO-DOWNLOAD
# ─────────────────────────────────────────────────────────────────────

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


def ensure_model():
    if os.path.isfile(MODEL_PATH):
        return MODEL_PATH
    print(f"[INIT] Downloading hand_landmarker.task ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"[INIT] Saved to {MODEL_PATH}")
    return MODEL_PATH


# ─────────────────────────────────────────────────────────────────────
# HAND DETECTOR (MediaPipe Tasks HandLandmarker only)
# ─────────────────────────────────────────────────────────────────────

class HandDetector:
    def __init__(self, min_detection_conf=0.6, min_tracking_conf=0.6):
        model_path = ensure_model()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_detection_conf,
            min_hand_presence_confidence=min_tracking_conf,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self._landmarker.detect(mp_image)
        if not results.hand_landmarks:
            return None, None, 0.0
        hand = results.hand_landmarks[0]
        landmarks = [(lm.x, lm.y, lm.z) for lm in hand]
        cat = results.handedness[0][0]
        return landmarks, cat.category_name, cat.score

    def close(self):
        self._landmarker.close()


# ─────────────────────────────────────────────────────────────────────
# LANDMARK CONSTANTS
# ─────────────────────────────────────────────────────────────────────

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

ROCK = "ROCK"
PAPER = "PAPER"
SCISSORS = "SCISSORS"
INVALID = "INVALID"

WINNING_RESPONSE = {ROCK: PAPER, PAPER: SCISSORS, SCISSORS: ROCK}

COLORS = {
    ROCK:     (0, 0, 255),
    PAPER:    (0, 200, 0),
    SCISSORS: (255, 165, 0),
    INVALID:  (128, 128, 128),
}


# ─────────────────────────────────────────────────────────────────────
# GEOMETRY HELPERS
# ─────────────────────────────────────────────────────────────────────

def _dist3d(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5


def _curl_ratio(landmarks, mcp, pip, dip, tip):
    straight = _dist3d(landmarks[mcp], landmarks[tip])
    chain = (_dist3d(landmarks[mcp], landmarks[pip]) +
             _dist3d(landmarks[pip], landmarks[dip]) +
             _dist3d(landmarks[dip], landmarks[tip]))
    if chain < 1e-9:
        return 0.0
    return straight / chain


def _is_finger_extended(landmarks, mcp, pip, dip, tip):
    return _curl_ratio(landmarks, mcp, pip, dip, tip) > 0.80


def _is_thumb_extended(landmarks, handedness):
    straight = _dist3d(landmarks[THUMB_CMC], landmarks[THUMB_TIP])
    chain = (_dist3d(landmarks[THUMB_CMC], landmarks[THUMB_MCP]) +
             _dist3d(landmarks[THUMB_MCP], landmarks[THUMB_IP]) +
             _dist3d(landmarks[THUMB_IP], landmarks[THUMB_TIP]))
    if chain < 1e-9:
        return False
    return (straight / chain) > 0.80


def get_curl_ratios(landmarks):
    if landmarks is None:
        return {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}
    t_straight = _dist3d(landmarks[THUMB_CMC], landmarks[THUMB_TIP])
    t_chain = (_dist3d(landmarks[THUMB_CMC], landmarks[THUMB_MCP]) +
               _dist3d(landmarks[THUMB_MCP], landmarks[THUMB_IP]) +
               _dist3d(landmarks[THUMB_IP], landmarks[THUMB_TIP]))
    thumb_r = t_straight / t_chain if t_chain > 1e-9 else 0.0
    return {
        "thumb":  thumb_r,
        "index":  _curl_ratio(landmarks, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
        "middle": _curl_ratio(landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
        "ring":   _curl_ratio(landmarks, RING_MCP, RING_PIP, RING_DIP, RING_TIP),
        "pinky":  _curl_ratio(landmarks, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
    }


# ─────────────────────────────────────────────────────────────────────
# RELAXED HEURISTIC CLASSIFIER
# ─────────────────────────────────────────────────────────────────────

def classify_gesture(landmarks, handedness, confidence, conf_threshold=0.6):
    """Classify hand gesture with relaxed finger-count rules.

    Rules:
        ROCK:     total extended fingers <= 1  (handles thumb poking out)
        SCISSORS: index AND middle extended, total extended is 2 or 3
                  (handles thumb or pinky popping out slightly)
        PAPER:    total extended >= 4  (handles thumb not fully extending)
        INVALID:  anything else

    Returns:
        (label, finger_state)
    """
    if landmarks is None or confidence < conf_threshold:
        return INVALID, [0, 0, 0, 0, 0]

    # --- Build finger state vector ---
    fingers = [0] * 5
    fingers[0] = 1 if _is_thumb_extended(landmarks, handedness) else 0
    fingers[1] = 1 if _is_finger_extended(landmarks, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP) else 0
    fingers[2] = 1 if _is_finger_extended(landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP) else 0
    fingers[3] = 1 if _is_finger_extended(landmarks, RING_MCP, RING_PIP, RING_DIP, RING_TIP) else 0
    fingers[4] = 1 if _is_finger_extended(landmarks, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP) else 0

    total_extended = sum(fingers)

    # --- Relaxed gesture mapping ---
    if total_extended <= 1:
        label = ROCK
    elif fingers[1] == 1 and fingers[2] == 1 and total_extended in (2, 3):
        label = SCISSORS
    elif total_extended >= 4:
        label = PAPER
    else:
        label = INVALID

    return label, fingers


# ─────────────────────────────────────────────────────────────────────
# CSV LOGGER  (records curl ratios for post-hoc analysis)
# ─────────────────────────────────────────────────────────────────────

class TestLogger:
    FIELDNAMES = [
        "timestamp", "predicted", "ground_truth", "correct",
        "latency_ms", "confidence",
        "fingers",
        "thumb_curl", "index_curl", "middle_curl", "ring_curl", "pinky_curl",
    ]

    def __init__(self, path="rps_heuristic_log.csv"):
        self.path = path
        file_exists = os.path.isfile(path)
        self._file = open(path, "a", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        if not file_exists:
            self._writer.writeheader()
        self.count = 0
        self.correct = 0

    def log(self, predicted, ground_truth, latency_ms, confidence, fingers, curl_ratios):
        is_correct = predicted == ground_truth
        self._writer.writerow({
            "timestamp":    datetime.now().isoformat(timespec="milliseconds"),
            "predicted":    predicted,
            "ground_truth": ground_truth,
            "correct":      1 if is_correct else 0,
            "latency_ms":   f"{latency_ms:.2f}",
            "confidence":   f"{confidence:.3f}",
            "fingers":      str(fingers),
            "thumb_curl":   f"{curl_ratios['thumb']:.4f}",
            "index_curl":   f"{curl_ratios['index']:.4f}",
            "middle_curl":  f"{curl_ratios['middle']:.4f}",
            "ring_curl":    f"{curl_ratios['ring']:.4f}",
            "pinky_curl":   f"{curl_ratios['pinky']:.4f}",
        })
        self._file.flush()
        self.count += 1
        if is_correct:
            self.correct += 1

    @property
    def accuracy(self):
        return (self.correct / self.count * 100.0) if self.count else 0.0

    def close(self):
        self._file.close()


# ─────────────────────────────────────────────────────────────────────
# DISPLAY HELPERS
# ─────────────────────────────────────────────────────────────────────

HAND_CONNECTIONS = [
    (WRIST, THUMB_CMC), (THUMB_CMC, THUMB_MCP), (THUMB_MCP, THUMB_IP), (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP), (INDEX_MCP, INDEX_PIP), (INDEX_PIP, INDEX_DIP), (INDEX_DIP, INDEX_TIP),
    (WRIST, MIDDLE_MCP), (MIDDLE_MCP, MIDDLE_PIP), (MIDDLE_PIP, MIDDLE_DIP), (MIDDLE_DIP, MIDDLE_TIP),
    (WRIST, RING_MCP), (RING_MCP, RING_PIP), (RING_PIP, RING_DIP), (RING_DIP, RING_TIP),
    (WRIST, PINKY_MCP), (PINKY_MCP, PINKY_PIP), (PINKY_PIP, PINKY_DIP), (PINKY_DIP, PINKY_TIP),
    (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, RING_MCP), (RING_MCP, PINKY_MCP),
    (THUMB_CMC, INDEX_MCP),
]


def _draw_text(frame, text, pos, font, scale, thickness, color):
    x, y = pos
    cv2.putText(frame, text, (x + 2, y + 2), font, scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness)


def draw_hand_landmarks(frame, landmarks):
    if landmarks is None:
        return
    h, w = frame.shape[:2]
    pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, pts[start], pts[end], (255, 255, 255), 2)
    joint_colors = {
        0: (128, 128, 128),
        **{i: (0, 128, 255) for i in range(1, 5)},
        **{i: (0, 255, 0) for i in range(5, 9)},
        **{i: (255, 255, 0) for i in range(9, 13)},
        **{i: (255, 0, 255) for i in range(13, 17)},
        **{i: (255, 0, 0) for i in range(17, 21)},
    }
    for i, pt in enumerate(pts):
        cv2.circle(frame, pt, 6, joint_colors[i], -1)
        cv2.circle(frame, pt, 6, (0, 0, 0), 1)


def draw_response_icon(frame, gesture, cx, cy, size=80):
    if gesture == ROCK:
        cv2.circle(frame, (cx, cy), size // 2, (0, 0, 255), -1)
        cv2.circle(frame, (cx, cy), size // 2, (0, 0, 180), 3)
        _draw_text(frame, "R", (cx - 12, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2, (255, 255, 255))
    elif gesture == PAPER:
        x1, y1 = cx - size // 2, cy - size // 2
        x2, y2 = cx + size // 2, cy + size // 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 150, 0), 3)
        _draw_text(frame, "P", (cx - 12, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2, (255, 255, 255))
    elif gesture == SCISSORS:
        d = size // 2
        cv2.line(frame, (cx - d, cy - d), (cx + d, cy + d), (255, 165, 0), 4)
        cv2.line(frame, (cx + d, cy - d), (cx - d, cy + d), (255, 165, 0), 4)
        _draw_text(frame, "S", (cx - 12, cy + size // 2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2, (255, 165, 0))


def draw_overlay(frame, label, fingers, timing, confidence, logger=None):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    user_color = COLORS.get(label, (255, 255, 255))

    # Top left: user gesture
    _draw_text(frame, "YOU:", (15, 40), font, 0.8, 2, (255, 255, 255))
    _draw_text(frame, label, (15, 85), font, 1.5, 3, user_color)

    # Top right: bot response
    response = WINNING_RESPONSE.get(label)
    if response:
        resp_color = COLORS.get(response, (255, 255, 255))
        _draw_text(frame, "BOT:", (w - 220, 40), font, 0.8, 2, (255, 255, 255))
        _draw_text(frame, response, (w - 220, 85), font, 1.5, 3, resp_color)
        draw_response_icon(frame, response, w - 110, 160, size=80)
    else:
        _draw_text(frame, "SHOW A", (w - 220, 40), font, 0.7, 2, (0, 200, 255))
        _draw_text(frame, "GESTURE!", (w - 220, 75), font, 0.7, 2, (0, 200, 255))

    # Bottom left: timing + info
    info_y = h - 140
    info_scale = 0.55
    lines = [
        f"Capture:    {timing['capture_ms']:5.1f} ms",
        f"Detection:  {timing['detect_ms']:5.1f} ms",
        f"Classify:   {timing['classify_ms']:5.1f} ms",
        f"Total:      {timing['total_ms']:5.1f} ms",
        f"Conf: {confidence:.2f}   Fingers: {fingers}",
    ]
    if logger is not None:
        lines.append(f"LOG: [r/p/s/n]  samples={logger.count}  acc={logger.accuracy:.1f}%")

    for i, line in enumerate(lines):
        ly = info_y + i * 22
        cv2.putText(frame, line, (12, ly + 1), font, info_scale, (0, 0, 0), 2)
        cv2.putText(frame, line, (10, ly), font, info_scale, (255, 255, 255), 1)

    return frame


# ─────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────

KEY_MAP = {
    ord("r"): ROCK,
    ord("p"): PAPER,
    ord("s"): SCISSORS,
    ord("n"): INVALID,
}


def parse_args():
    parser = argparse.ArgumentParser(description="ME-4405 RPS Heuristic Tester")
    parser.add_argument("--test", action="store_true",
                        help="Enable logging mode (r/p/s/n to log ground truth)")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.6, help="Min confidence (default: 0.6)")
    parser.add_argument("--csv", type=str, default="rps_heuristic_log.csv",
                        help="CSV output path (default: rps_heuristic_log.csv)")
    return parser.parse_args()


def main():
    args = parse_args()

    print("[INIT] Opening camera...")
    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        raise RuntimeError("Cannot open camera")
    time.sleep(1)

    print("[INIT] Loading MediaPipe HandLandmarker...")
    detector = HandDetector(min_detection_conf=args.conf, min_tracking_conf=args.conf)

    logger = TestLogger(args.csv) if args.test else None

    if args.test:
        print(f"[TEST] Logging to {args.csv}")
        print("[TEST] Press r/p/s/n to record ground truth")

    print("[INIT] Ready. Press 'q'/ESC to quit, 'd' to dump, 'f' to freeze.\n")

    current_label = INVALID
    current_fingers = [0, 0, 0, 0, 0]
    current_conf = 0.0
    current_timing = {"capture_ms": 0, "detect_ms": 0, "classify_ms": 0, "total_ms": 0}
    current_ratios = {}
    current_landmarks = None
    frozen = False
    frozen_frame = None
    dump_count = 0

    try:
        while True:
            t_start = time.perf_counter()

            if not frozen:
                t0 = time.perf_counter()
                grabbed, frame = cam.read()
                if not grabbed or frame is None:
                    continue
                t_capture = time.perf_counter()

                landmarks, handedness, confidence = detector.process(frame)
                t_detect = time.perf_counter()

                label, fingers = classify_gesture(
                    landmarks, handedness, confidence, conf_threshold=args.conf
                )
                t_classify = time.perf_counter()

                current_timing = {
                    "capture_ms":  (t_capture - t0) * 1000,
                    "detect_ms":   (t_detect - t_capture) * 1000,
                    "classify_ms": (t_classify - t_detect) * 1000,
                    "total_ms":    (t_classify - t_start) * 1000,
                }
                current_label = label
                current_fingers = fingers
                current_conf = confidence
                current_ratios = get_curl_ratios(landmarks)
                current_landmarks = landmarks
            else:
                frame = frozen_frame.copy()

            # Draw hand skeleton
            draw_hand_landmarks(frame, current_landmarks)

            # Draw curl ratio bars (right side)
            h, w = frame.shape[:2]
            font = cv2.FONT_HERSHEY_SIMPLEX
            debug_x = w - 260
            debug_y = h - 160
            cv2.putText(frame, "CURL RATIOS (>0.8=ext)", (debug_x, debug_y - 5),
                        font, 0.45, (0, 0, 0), 2)
            cv2.putText(frame, "CURL RATIOS (>0.8=ext)", (debug_x, debug_y - 5),
                        font, 0.45, (0, 255, 255), 1)
            for i, (name, val) in enumerate(current_ratios.items()):
                color = (0, 255, 0) if val > 0.8 else (0, 0, 255)
                bar_len = int(val * 100)
                line_y = debug_y + 18 + i * 22
                txt = f"{name:6s}: {val:.3f}"
                cv2.putText(frame, txt, (debug_x, line_y), font, 0.45, (0, 0, 0), 2)
                cv2.putText(frame, txt, (debug_x, line_y), font, 0.45, color, 1)
                bar_x = debug_x + 130
                cv2.rectangle(frame, (bar_x, line_y - 10), (bar_x + bar_len, line_y), color, -1)
                thresh_x = bar_x + 80  # threshold line at 0.80
                cv2.line(frame, (thresh_x, line_y - 12), (thresh_x, line_y + 2), (255, 255, 255), 1)

            if frozen:
                cv2.putText(frame, "FROZEN (f=unfreeze, d=dump)", (15, h - 10),
                            font, 0.6, (0, 0, 0), 3)
                cv2.putText(frame, "FROZEN (f=unfreeze, d=dump)", (15, h - 10),
                            font, 0.6, (0, 0, 255), 2)

            # Draw overlay
            display = draw_overlay(
                frame, current_label, current_fingers,
                current_timing, current_conf, logger=logger,
            )
            cv2.imshow("ME-4405 RPS Heuristic Test", display)

            # Handle keys
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            if key == ord("f"):
                frozen = not frozen
                if frozen:
                    frozen_frame = frame.copy()
                    print("[FREEZE] Frame frozen.")
                else:
                    print("[FREEZE] Unfrozen.")

            if key == ord("d") and current_landmarks is not None:
                dump_count += 1
                print(f"\n{'='*60}")
                print(f"  DEBUG DUMP #{dump_count}")
                print(f"{'='*60}")
                print(f"  Predicted: {current_label}   Fingers: {current_fingers}")
                print(f"  Confidence: {current_conf:.3f}")
                print(f"  Curl ratios:")
                for name, val in current_ratios.items():
                    ext = "EXTENDED" if val > 0.8 else "curled"
                    print(f"    {name:6s}: {val:.4f}  ({ext})")
                print(f"{'='*60}\n")

            if args.test and key in KEY_MAP:
                gt = KEY_MAP[key]
                logger.log(
                    current_label, gt,
                    current_timing["total_ms"], current_conf,
                    current_fingers, current_ratios,
                )
                match = "OK" if current_label == gt else "MISS"
                print(
                    f"[LOG] pred={current_label:8s}  gt={gt:8s}  "
                    f"{match}  lat={current_timing['total_ms']:.1f}ms  "
                    f"conf={current_conf:.2f}  "
                    f"acc={logger.accuracy:.1f}%  "
                    f"({logger.count} samples)"
                )

    except KeyboardInterrupt:
        print("\n[EXIT] Interrupted.")

    finally:
        cam.release()
        detector.close()
        cv2.destroyAllWindows()
        if logger:
            print(f"\n{'='*50}")
            print(f"  Results: {logger.correct}/{logger.count} correct")
            print(f"  Accuracy: {logger.accuracy:.1f}%")
            print(f"  CSV: {logger.path}")
            print(f"{'='*50}")
            logger.close()
        print("[EXIT] Done.")


if __name__ == "__main__":
    main()
