#!/usr/bin/env python3
"""
ME-4405 Mechatronics — RPS Demo using MediaPipe Gesture Recognizer
===================================================================
Uses the MediaPipe GestureRecognizer task (pre-trained canned gestures)
instead of manual landmark heuristics.

Gesture mapping:
    Closed_Fist  → ROCK
    Open_Palm    → PAPER
    Victory      → SCISSORS

Usage:
    python rps_gesture.py              # Normal mode
    python rps_gesture.py --test       # Test/logging mode (records to CSV)
    python rps_gesture.py --help       # Show all options

Controls:
    q / ESC     Quit
    d           Dump debug info to terminal
    f           Freeze/unfreeze frame
    (Test mode only)
    r           Log ground truth = ROCK
    p           Log ground truth = PAPER
    s           Log ground truth = SCISSORS
    n           Log ground truth = INVALID
"""

import argparse
import csv
import os
import time
from datetime import datetime

import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    GestureRecognizer,
    GestureRecognizerOptions,
    GestureRecognizerResult,
    RunningMode,
)
from mediapipe.tasks.python.components.processors import ClassifierOptions


# ─────────────────────────────────────────────────────────────────────
# MODEL AUTO-DOWNLOAD
# ─────────────────────────────────────────────────────────────────────

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task"
)
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gesture_recognizer.task")


def ensure_model(custom_path=None):
    """Return model path, downloading the default if needed."""
    if custom_path:
        if not os.path.isfile(custom_path):
            raise FileNotFoundError(f"Custom model not found: {custom_path}")
        print(f"[INIT] Using custom model: {custom_path}")
        return custom_path
    if os.path.isfile(DEFAULT_MODEL_PATH):
        return DEFAULT_MODEL_PATH
    print("[INIT] Downloading gesture_recognizer.task ...")
    urllib.request.urlretrieve(DEFAULT_MODEL_URL, DEFAULT_MODEL_PATH)
    print(f"[INIT] Saved to {DEFAULT_MODEL_PATH}")
    return DEFAULT_MODEL_PATH


# ─────────────────────────────────────────────────────────────────────
# GESTURE → RPS MAPPING
# ─────────────────────────────────────────────────────────────────────

ROCK = "ROCK"
PAPER = "PAPER"
SCISSORS = "SCISSORS"
INVALID = "INVALID"

# MediaPipe gesture name → our RPS label
# Covers both pre-trained canned gestures AND custom-trained folder names
GESTURE_MAP = {
    # Pre-trained canned gestures
    "Closed_Fist": ROCK,
    "Open_Palm":   PAPER,
    "Victory":     SCISSORS,
    # Custom-trained (folder names from rps_data_sample)
    "rock":        ROCK,
    "paper":       PAPER,
    "scissors":    SCISSORS,
}

WINNING_RESPONSE = {
    ROCK:     PAPER,
    PAPER:    SCISSORS,
    SCISSORS: ROCK,
}

COLORS = {
    ROCK:     (0, 0, 255),      # Red
    PAPER:    (0, 200, 0),      # Green
    SCISSORS: (255, 165, 0),    # Orange
    INVALID:  (128, 128, 128),  # Gray
}


# ─────────────────────────────────────────────────────────────────────
# DETECTOR WRAPPER
# ─────────────────────────────────────────────────────────────────────

class GestureDetector:
    """Wraps MediaPipe GestureRecognizer for single-image mode."""

    def __init__(self, min_detection_conf=0.5, min_tracking_conf=0.5,
                 custom_model=None, gesture_threshold=0.15):
        model_path = ensure_model(custom_model)
        options = GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_detection_conf,
            min_hand_presence_confidence=min_tracking_conf,
            # Lower the gesture classifier threshold so it doesn't
            # fall back to "None" so aggressively
            canned_gesture_classifier_options=ClassifierOptions(
                score_threshold=gesture_threshold,
                category_allowlist=["Closed_Fist", "Open_Palm", "Victory",
                                    "None", "Pointing_Up", "Thumb_Up",
                                    "Thumb_Down", "ILoveYou"],
            ),
        )
        self._recognizer = GestureRecognizer.create_from_options(options)

    def process(self, frame_bgr):
        """Run gesture recognition on a BGR frame.

        Returns:
            gesture_name: raw MediaPipe gesture name (e.g. "Closed_Fist") or None
            gesture_score: confidence for the gesture, or 0.0
            landmarks: list of 21 (x, y, z) tuples, or None
            handedness: "Left" or "Right", or None
            hand_conf: hand detection confidence, or 0.0
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        result = self._recognizer.recognize(mp_image)

        if not result.hand_landmarks:
            return None, 0.0, None, None, 0.0

        # Landmarks
        hand = result.hand_landmarks[0]
        landmarks = [(lm.x, lm.y, lm.z) for lm in hand]

        # Handedness
        cat = result.handedness[0][0]
        handedness = cat.category_name
        hand_conf = cat.score

        # Gesture
        gesture_name = None
        gesture_score = 0.0
        if result.gestures and result.gestures[0]:
            g = result.gestures[0][0]
            gesture_name = g.category_name
            gesture_score = g.score

        return gesture_name, gesture_score, landmarks, handedness, hand_conf

    def close(self):
        self._recognizer.close()


# ─────────────────────────────────────────────────────────────────────
# DRAWING HELPERS
# ─────────────────────────────────────────────────────────────────────

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


# ─────────────────────────────────────────────────────────────────────
# LANDMARK HEURISTIC FALLBACK (used in hybrid mode)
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


def _landmark_classify(landmarks):
    """Classify gesture from landmarks using curl ratios.

    Thresholds calibrated from real hand data:
      - EXTENDED = curl > 0.80 (finger is straight)
      - CURLED   = curl < 0.65 (finger is bent)
      - Between 0.65-0.80 = ambiguous, don't guess

    Key insight: thumb reads as extended (~0.83) even in a fist,
    so ROCK ignores the thumb entirely.
    """
    if landmarks is None:
        return INVALID, "no hand"

    # Compute curl ratios
    t_straight = _dist3d(landmarks[THUMB_CMC], landmarks[THUMB_TIP])
    t_chain = (_dist3d(landmarks[THUMB_CMC], landmarks[THUMB_MCP]) +
               _dist3d(landmarks[THUMB_MCP], landmarks[THUMB_IP]) +
               _dist3d(landmarks[THUMB_IP], landmarks[THUMB_TIP]))
    thumb_r = t_straight / t_chain if t_chain > 1e-9 else 0.0

    index_r = _curl_ratio(landmarks, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
    middle_r = _curl_ratio(landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
    ring_r = _curl_ratio(landmarks, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
    pinky_r = _curl_ratio(landmarks, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)

    EXT = 0.78   # above this = extended
    CURL = 0.72  # below this = curled

    curls_str = f"[T:{thumb_r:.2f} I:{index_r:.2f} M:{middle_r:.2f} R:{ring_r:.2f} P:{pinky_r:.2f}]"

    # ROCK: all 4 non-thumb fingers curled.
    # Thumb curl ratio can't distinguish fist from thumbs-up (~0.83-0.99
    # in both), so check thumb tip position: in a thumbs-up the thumb tip
    # sticks out far above (lower y) the index MCP. In a fist it stays close.
    if index_r < CURL and middle_r < CURL and ring_r < CURL and pinky_r < CURL:
        thumb_tip_y = landmarks[THUMB_TIP][1]
        index_mcp_y = landmarks[INDEX_MCP][1]
        # If thumb tip is significantly above the index knuckle = thumbs-up
        if thumb_tip_y < index_mcp_y - 0.08:
            return INVALID, f"landmark thumbs-up  {curls_str}"
        return ROCK, f"landmark fist  {curls_str}"

    # PAPER: all 5 fingers extended
    if (thumb_r > EXT and index_r > EXT and middle_r > EXT
            and ring_r > EXT and pinky_r > EXT):
        return PAPER, f"landmark open  {curls_str}"

    # SCISSORS: index + middle extended, ring + pinky curled
    if (index_r > EXT and middle_r > EXT
            and ring_r < CURL and pinky_r < CURL):
        return SCISSORS, f"landmark V  {curls_str}"

    return INVALID, f"landmark unclear  {curls_str}"


HAND_CONNECTIONS = [
    (WRIST, THUMB_CMC), (THUMB_CMC, THUMB_MCP), (THUMB_MCP, THUMB_IP), (THUMB_IP, THUMB_TIP),
    (WRIST, INDEX_MCP), (INDEX_MCP, INDEX_PIP), (INDEX_PIP, INDEX_DIP), (INDEX_DIP, INDEX_TIP),
    (WRIST, MIDDLE_MCP), (MIDDLE_MCP, MIDDLE_PIP), (MIDDLE_PIP, MIDDLE_DIP), (MIDDLE_DIP, MIDDLE_TIP),
    (WRIST, RING_MCP), (RING_MCP, RING_PIP), (RING_PIP, RING_DIP), (RING_DIP, RING_TIP),
    (WRIST, PINKY_MCP), (PINKY_MCP, PINKY_PIP), (PINKY_PIP, PINKY_DIP), (PINKY_DIP, PINKY_TIP),
    (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, RING_MCP), (RING_MCP, PINKY_MCP),
    (THUMB_CMC, INDEX_MCP),
]


def draw_hand_landmarks(frame, landmarks):
    """Draw the 21 hand landmarks and skeleton connections."""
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


def _draw_text(frame, text, pos, font, scale, thickness, color):
    x, y = pos
    cv2.putText(frame, text, (x + 2, y + 2), font, scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness)


def draw_response_icon(frame, gesture, cx, cy, size=80):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if gesture == ROCK:
        cv2.circle(frame, (cx, cy), size // 2, (0, 0, 255), -1)
        cv2.circle(frame, (cx, cy), size // 2, (0, 0, 180), 3)
        _draw_text(frame, "R", (cx - 12, cy + 10), font, 0.8, 2, (255, 255, 255))
    elif gesture == PAPER:
        x1, y1 = cx - size // 2, cy - size // 2
        x2, y2 = cx + size // 2, cy + size // 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 150, 0), 3)
        _draw_text(frame, "P", (cx - 12, cy + 10), font, 0.8, 2, (255, 255, 255))
    elif gesture == SCISSORS:
        d = size // 2
        cv2.line(frame, (cx - d, cy - d), (cx + d, cy + d), (255, 165, 0), 4)
        cv2.line(frame, (cx + d, cy - d), (cx - d, cy + d), (255, 165, 0), 4)
        _draw_text(frame, "S", (cx - 12, cy + size // 2 + 25), font, 0.8, 2, (255, 165, 0))


def draw_overlay(frame, label, gesture_name, gesture_score, timing, hand_conf,
                 source="gesture", test_mode=False, custom_model=False):
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    user_color = COLORS.get(label, (255, 255, 255))

    # Top left: USER gesture
    _draw_text(frame, "YOU:", (15, 40), font, 0.8, 2, (255, 255, 255))
    _draw_text(frame, label, (15, 85), font, 1.5, 3, user_color)

    # Show which method produced this result
    if gesture_name and source == "gesture":
        raw_txt = f"(gesture: {gesture_name} {gesture_score:.2f})"
    elif source == "landmark":
        raw_txt = "(fallback: landmark heuristic)"
    else:
        raw_txt = ""
    if raw_txt:
        _draw_text(frame, raw_txt, (15, 115), font, 0.5, 1, (200, 200, 200))

    # Top right: BOT response
    response = WINNING_RESPONSE.get(label)
    if response:
        resp_color = COLORS.get(response, (255, 255, 255))
        _draw_text(frame, "BOT:", (w - 220, 40), font, 0.8, 2, (255, 255, 255))
        _draw_text(frame, response, (w - 220, 85), font, 1.5, 3, resp_color)
        draw_response_icon(frame, response, w - 110, 160, size=80)
    else:
        _draw_text(frame, "SHOW A", (w - 220, 40), font, 0.7, 2, (0, 200, 255))
        _draw_text(frame, "GESTURE!", (w - 220, 75), font, 0.7, 2, (0, 200, 255))

    # Bottom left: timing
    info_y = h - 120
    lines = [
        f"Capture:    {timing['capture_ms']:5.1f} ms",
        f"Recognize:  {timing['recognize_ms']:5.1f} ms",
        f"Total:      {timing['total_ms']:5.1f} ms",
        f"Hand conf: {hand_conf:.2f}  Gesture: {gesture_score:.2f}",
        f"Source: {source}",
    ]
    if test_mode:
        lines.append("TEST MODE  [r/p/s/n to log]")

    for i, line in enumerate(lines):
        ly = info_y + i * 22
        cv2.putText(frame, line, (12, ly + 1), font, 0.55, (0, 0, 0), 2)
        cv2.putText(frame, line, (10, ly), font, 0.55, (255, 255, 255), 1)

    # Method label — top center
    mode = "Hybrid" if not custom_model else "Hybrid (Custom model)"
    _draw_text(frame, f"MODE: {mode}", (w // 2 - 120, 30),
               font, 0.55, 1, (0, 255, 255))


# ─────────────────────────────────────────────────────────────────────
# CSV TEST LOGGER
# ─────────────────────────────────────────────────────────────────────

class TestLogger:
    FIELDNAMES = [
        "timestamp", "predicted", "ground_truth",
        "latency_ms", "hand_confidence", "gesture_name", "gesture_score",
    ]

    def __init__(self, path="rps_gesture_log.csv"):
        self.path = path
        file_exists = os.path.isfile(path)
        self._file = open(path, "a", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        if not file_exists:
            self._writer.writeheader()
        self.count = 0
        self.correct = 0

    def log(self, predicted, ground_truth, latency_ms, hand_conf, gesture_name, gesture_score):
        self._writer.writerow({
            "timestamp":       datetime.now().isoformat(timespec="milliseconds"),
            "predicted":       predicted,
            "ground_truth":    ground_truth,
            "latency_ms":      f"{latency_ms:.2f}",
            "hand_confidence": f"{hand_conf:.3f}",
            "gesture_name":    gesture_name or "",
            "gesture_score":   f"{gesture_score:.3f}",
        })
        self._file.flush()
        self.count += 1
        if predicted == ground_truth:
            self.correct += 1

    @property
    def accuracy(self):
        return (self.correct / self.count * 100.0) if self.count else 0.0

    def close(self):
        self._file.close()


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
    parser = argparse.ArgumentParser(
        description="ME-4405 RPS — MediaPipe GestureRecognizer version"
    )
    parser.add_argument("--test", action="store_true",
                        help="Enable test/logging mode")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera index (default: 0)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="Minimum detection confidence (default: 0.5)")
    parser.add_argument("--csv", type=str, default="rps_gesture_log.csv",
                        help="CSV output path for test mode")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to custom .task model (default: downloads pre-trained)")
    parser.add_argument("--gesture-thresh", type=float, default=0.15,
                        help="Gesture classifier score threshold (default: 0.15, lower=more sensitive)")
    return parser.parse_args()


def main():
    args = parse_args()

    print("[INIT] Opening camera...")
    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        raise RuntimeError("Cannot open camera")
    time.sleep(1)

    model_type = "custom" if args.model else "pre-trained"
    print(f"[INIT] Loading MediaPipe GestureRecognizer model ({model_type})...")
    detector = GestureDetector(
        min_detection_conf=args.conf,
        min_tracking_conf=args.conf,
        custom_model=args.model,
        gesture_threshold=args.gesture_thresh,
    )

    logger = TestLogger(args.csv) if args.test else None

    if args.test:
        print(f"[TEST] Logging to {args.csv}")
        print("[TEST] Press r/p/s/n to record ground truth")

    print("[INIT] Pipeline ready.  Press 'q' or ESC to quit.")
    print("       Press 'd' to dump debug info, 'f' to freeze/unfreeze.\n")

    current_label = INVALID
    current_gesture_name = None
    current_gesture_score = 0.0
    current_hand_conf = 0.0
    current_landmarks = None
    current_source = "none"
    current_timing = {"capture_ms": 0, "recognize_ms": 0, "total_ms": 0}
    frozen = False
    frozen_frame = None

    try:
        while True:
            t_start = time.perf_counter()

            if not frozen:
                t0 = time.perf_counter()
                grabbed, frame = cam.read()
                if not grabbed or frame is None:
                    continue
                t_capture = time.perf_counter()

                # Run gesture recognition
                gesture_name, gesture_score, landmarks, handedness, hand_conf = detector.process(frame)
                t_recognize = time.perf_counter()

                # HYBRID: gesture recognizer first, landmark fallback if None
                source = "none"
                if gesture_name and gesture_name in GESTURE_MAP:
                    label = GESTURE_MAP[gesture_name]
                    source = "gesture"
                elif gesture_name == "None" and landmarks is not None:
                    # Gesture recognizer sees a hand but can't classify —
                    # fall back to landmark heuristics
                    label, _note = _landmark_classify(landmarks)
                    source = "landmark"
                elif landmarks is not None:
                    # Unknown gesture name, try landmarks
                    label, _note = _landmark_classify(landmarks)
                    source = "landmark"
                else:
                    label = INVALID

                current_timing = {
                    "capture_ms":   (t_capture - t0) * 1000,
                    "recognize_ms": (t_recognize - t_capture) * 1000,
                    "total_ms":     (t_recognize - t_start) * 1000,
                }

                current_label = label
                current_gesture_name = gesture_name
                current_gesture_score = gesture_score
                current_hand_conf = hand_conf
                current_landmarks = landmarks
                current_source = source
            else:
                frame = frozen_frame.copy()

            # Draw hand skeleton
            draw_hand_landmarks(frame, current_landmarks)

            # Draw frozen indicator
            if frozen:
                h, w = frame.shape[:2]
                cv2.putText(frame, "FROZEN (f=unfreeze, d=dump)", (15, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(frame, "FROZEN (f=unfreeze, d=dump)", (15, h - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Draw overlay
            draw_overlay(
                frame, current_label,
                current_gesture_name, current_gesture_score,
                current_timing, current_hand_conf,
                source=current_source,
                test_mode=args.test,
                custom_model=args.model is not None,
            )
            cv2.imshow("ME-4405 RPS (GestureRecognizer)", frame)

            # Keys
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

            if key == ord("d"):
                print(f"\n{'='*60}")
                print(f"  Gesture: {current_gesture_name}  score={current_gesture_score:.3f}")
                print(f"  Mapped:  {current_label}  (source: {current_source})")
                print(f"  Hand conf: {current_hand_conf:.3f}")
                if current_landmarks:
                    print(f"  Landmarks (21 points):")
                    for idx, lm in enumerate(current_landmarks):
                        print(f"    [{idx:2d}] x={lm[0]:.4f}  y={lm[1]:.4f}  z={lm[2]:.4f}")
                print(f"{'='*60}\n")

            if args.test and key in KEY_MAP:
                gt = KEY_MAP[key]
                logger.log(
                    current_label, gt,
                    current_timing["total_ms"], current_hand_conf,
                    current_gesture_name, current_gesture_score,
                )
                match = "OK" if current_label == gt else "MISS"
                print(
                    f"[LOG] pred={current_label:8s}  gt={gt:8s}  "
                    f"{match}  gesture={current_gesture_name}({current_gesture_score:.2f})  "
                    f"lat={current_timing['total_ms']:.1f}ms  "
                    f"running acc={logger.accuracy:.1f}%  "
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
            print(f"  Test Results: {logger.correct}/{logger.count} correct")
            print(f"  Accuracy:     {logger.accuracy:.1f}%")
            print(f"  Log saved to: {logger.path}")
            print(f"{'='*50}")
            logger.close()
        print(f"  Last timing:  {current_timing}")
        print("[EXIT] Done.")


if __name__ == "__main__":
    main()
