#!/usr/bin/env python3
"""
ME-4405 Mechatronics — Subsystem Demo 1: Rock-Paper-Scissors CV Pipeline
=========================================================================
Hardware:  Logitech C270 (720p, 30fps) → Laptop (Intel i9)
Stack:     Python + OpenCV + MediaPipe Hands
Output:    Live window with gesture classification overlay + per-frame latency

Usage:
    python rps_demo.py              # Normal mode
    python rps_demo.py --test       # Test/logging mode (records to CSV)
    python rps_demo.py --help       # Show all options

Controls:
    q / ESC     Quit
    d           Dump debug info (curl ratios + landmarks) to terminal
    f           Freeze/unfreeze frame (hold pose, then press d to dump)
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
# 2. MODEL AUTO-DOWNLOAD
#    Downloads hand_landmarker.task on first run if not already present.
# ─────────────────────────────────────────────────────────────────────

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


def ensure_model():
    """Download the hand landmarker model if it doesn't exist locally."""
    if os.path.isfile(MODEL_PATH):
        return MODEL_PATH
    print(f"[INIT] Downloading hand_landmarker.task ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"[INIT] Saved to {MODEL_PATH}")
    return MODEL_PATH


# ─────────────────────────────────────────────────────────────────────
# 3. MEDIAPIPE HANDS WRAPPER  (Tasks API — HandLandmarker)
#    Thin wrapper that returns the 21 normalized landmarks plus
#    handedness for a single hand.
# ─────────────────────────────────────────────────────────────────────

class HandDetector:
    """Extracts 21 hand landmarks via the MediaPipe Tasks HandLandmarker.

    Returns landmarks as a list of (x, y, z) tuples in normalized
    image coordinates, plus the handedness label ("Left" / "Right").
    """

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
        """Run MediaPipe on a BGR frame.

        Returns:
            landmarks: list of 21 (x, y, z) tuples, or None
            handedness: "Left" or "Right", or None
            confidence: detection score 0-1, or 0.0
        """
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        results = self._landmarker.detect(mp_image)

        if not results.hand_landmarks:
            return None, None, 0.0

        hand = results.hand_landmarks[0]
        landmarks = [(lm.x, lm.y, lm.z) for lm in hand]

        # Handedness and confidence
        cat = results.handedness[0][0]
        handedness = cat.category_name   # "Left" or "Right"
        confidence = cat.score           # 0.0 – 1.0

        return landmarks, handedness, confidence

    def close(self):
        self._landmarker.close()


# ─────────────────────────────────────────────────────────────────────
# 4. HEURISTIC GESTURE CLASSIFIER
#    Computes a 5-element finger-state vector [thumb, index, middle,
#    ring, pinky] where 1 = extended, 0 = curled.  Then maps the
#    vector to a gesture label.
#
#    MediaPipe landmark indices (for reference):
#      Thumb:  1=CMC  2=MCP  3=IP   4=TIP
#      Index:  5=MCP  6=PIP  7=DIP  8=TIP
#      Middle: 9=MCP 10=PIP 11=DIP 12=TIP
#      Ring:  13=MCP 14=PIP 15=DIP 16=TIP
#      Pinky: 17=MCP 18=PIP 19=DIP 20=TIP
# ─────────────────────────────────────────────────────────────────────

# Landmark index constants
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Gesture label constants
ROCK     = "ROCK"
PAPER    = "PAPER"
SCISSORS = "SCISSORS"
INVALID  = "INVALID"

# Winning response lookup — the gesture that beats the user's gesture
WINNING_RESPONSE = {
    ROCK:     PAPER,
    PAPER:    SCISSORS,
    SCISSORS: ROCK,
}

# Simple emoji-style text for each gesture
GESTURE_ICON = {
    ROCK:     "ROCK",
    PAPER:    "PAPER",
    SCISSORS: "SCISSORS",
    INVALID:  "?",
}


def _dist3d(a, b):
    """3D Euclidean distance between two landmark tuples."""
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5


def _curl_ratio(landmarks, mcp, pip, dip, tip):
    """Ratio of straight-line distance to chain distance along a finger.

    Returns a value between 0 and 1:
      ~0.9-1.0  = finger fully extended (straight)
      ~0.3-0.5  = finger curled (tip near MCP)

    This is truly orientation-invariant — it only measures the
    finger's own bone geometry, not its position relative to the
    camera or wrist.
    """
    straight = _dist3d(landmarks[mcp], landmarks[tip])
    chain = (_dist3d(landmarks[mcp], landmarks[pip]) +
             _dist3d(landmarks[pip], landmarks[dip]) +
             _dist3d(landmarks[dip], landmarks[tip]))
    if chain < 1e-9:
        return 0.0
    return straight / chain


def _is_finger_extended(landmarks, mcp, pip, dip, tip):
    """Is a finger extended? Uses curl ratio (straight / chain distance).

    Threshold of 0.80 — extended fingers are ~0.85-1.0, curled ~0.3-0.5.
    """
    return _curl_ratio(landmarks, mcp, pip, dip, tip) > 0.80


def _is_finger_curled(landmarks, mcp, pip, dip, tip):
    """Is a finger curled? Uses curl ratio < 0.65."""
    return _curl_ratio(landmarks, mcp, pip, dip, tip) < 0.65


def _is_thumb_extended(landmarks, handedness):
    """Is the thumb extended? Uses curl ratio along thumb joints."""
    straight = _dist3d(landmarks[THUMB_CMC], landmarks[THUMB_TIP])
    chain = (_dist3d(landmarks[THUMB_CMC], landmarks[THUMB_MCP]) +
             _dist3d(landmarks[THUMB_MCP], landmarks[THUMB_IP]) +
             _dist3d(landmarks[THUMB_IP], landmarks[THUMB_TIP]))
    if chain < 1e-9:
        return False
    return (straight / chain) > 0.80


def get_curl_ratios(landmarks):
    """Return dict of curl ratios for all 5 fingers. For debugging."""
    if landmarks is None:
        return {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "pinky": 0.0}

    # Thumb uses CMC→MCP→IP→TIP chain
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


def classify_gesture(landmarks, handedness, confidence, conf_threshold=0.6):
    """Classify hand gesture from 21 MediaPipe landmarks.

    Uses orientation-invariant distance checks so the hand can face
    the camera at any angle (front-on, from the side, looking down).

    Args:
        landmarks:  list of 21 (x, y, z) tuples (normalized 0-1)
        handedness: "Left" or "Right"
        confidence: MediaPipe detection confidence (0-1)
        conf_threshold: minimum confidence to attempt classification

    Returns:
        (label, finger_state)
        label:        "ROCK", "PAPER", "SCISSORS", or "INVALID"
        finger_state: [thumb, index, middle, ring, pinky]  (1=up, 0=down)
    """
    if landmarks is None or confidence < conf_threshold:
        return INVALID, [0, 0, 0, 0, 0]

    # --- Finger state detection (orientation-invariant) ---
    fingers = [0] * 5

    fingers[0] = 1 if _is_thumb_extended(landmarks, handedness) else 0
    fingers[1] = 1 if _is_finger_extended(landmarks, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP) else 0
    fingers[2] = 1 if _is_finger_extended(landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP) else 0
    fingers[3] = 1 if _is_finger_extended(landmarks, RING_MCP, RING_PIP, RING_DIP, RING_TIP) else 0
    fingers[4] = 1 if _is_finger_extended(landmarks, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP) else 0

    # --- Map finger vector to gesture ---
    # Use curl ratios directly for more robust classification.
    # Thumb reads as "extended" even in a fist (~0.83 avg), so
    # ROCK ignores the thumb entirely.

    index_r = _curl_ratio(landmarks, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP)
    middle_r = _curl_ratio(landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP)
    ring_r = _curl_ratio(landmarks, RING_MCP, RING_PIP, RING_DIP, RING_TIP)
    pinky_r = _curl_ratio(landmarks, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)

    EXT = 0.78
    CURL = 0.72

    if index_r < CURL and middle_r < CURL and ring_r < CURL and pinky_r < CURL:
        # All 4 non-thumb fingers curled — reject thumbs-up by checking
        # if thumb tip sticks out far above the index knuckle
        thumb_tip_y = landmarks[THUMB_TIP][1]
        index_mcp_y = landmarks[INDEX_MCP][1]
        if thumb_tip_y < index_mcp_y - 0.08:
            label = INVALID  # thumbs-up, not a fist
        else:
            label = ROCK
    elif fingers[0] == 1 and index_r > EXT and middle_r > EXT and ring_r > EXT and pinky_r > EXT:
        # All 5 extended = PAPER
        label = PAPER
    elif index_r > EXT and middle_r > EXT and ring_r < CURL and pinky_r < CURL:
        # Index + middle extended, ring + pinky curled = SCISSORS
        label = SCISSORS
    else:
        label = INVALID

    return label, fingers


# ─────────────────────────────────────────────────────────────────────
# 5. DISPLAY OVERLAY
#    Draws the classification result, latency, and finger state onto
#    the frame for the live preview window.
# ─────────────────────────────────────────────────────────────────────

# Color scheme (BGR)
COLORS = {
    ROCK:     (0, 0, 255),      # Red
    PAPER:    (0, 200, 0),      # Green
    SCISSORS: (255, 165, 0),    # Orange
    INVALID:  (128, 128, 128),  # Gray
}

# MediaPipe hand skeleton connections (same as their website)
HAND_CONNECTIONS = [
    # Thumb
    (WRIST, THUMB_CMC), (THUMB_CMC, THUMB_MCP), (THUMB_MCP, THUMB_IP), (THUMB_IP, THUMB_TIP),
    # Index
    (WRIST, INDEX_MCP), (INDEX_MCP, INDEX_PIP), (INDEX_PIP, INDEX_DIP), (INDEX_DIP, INDEX_TIP),
    # Middle
    (WRIST, MIDDLE_MCP), (MIDDLE_MCP, MIDDLE_PIP), (MIDDLE_PIP, MIDDLE_DIP), (MIDDLE_DIP, MIDDLE_TIP),
    # Ring
    (WRIST, RING_MCP), (RING_MCP, RING_PIP), (RING_PIP, RING_DIP), (RING_DIP, RING_TIP),
    # Pinky
    (WRIST, PINKY_MCP), (PINKY_MCP, PINKY_PIP), (PINKY_PIP, PINKY_DIP), (PINKY_DIP, PINKY_TIP),
    # Palm
    (INDEX_MCP, MIDDLE_MCP), (MIDDLE_MCP, RING_MCP), (RING_MCP, PINKY_MCP),
    (THUMB_CMC, INDEX_MCP),
]


def draw_hand_landmarks(frame, landmarks):
    """Draw the 21 hand landmarks and skeleton connections onto the frame."""
    if landmarks is None:
        return
    h, w = frame.shape[:2]

    # Convert normalized coords to pixel coords
    pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]

    # Draw connections (white lines)
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, pts[start], pts[end], (255, 255, 255), 2)

    # Draw landmark points — color by finger group
    joint_colors = {
        0: (128, 128, 128),    # Wrist — gray
        1: (0, 128, 255),      # Thumb — orange
        2: (0, 128, 255),
        3: (0, 128, 255),
        4: (0, 128, 255),
        5: (0, 255, 0),        # Index — green
        6: (0, 255, 0),
        7: (0, 255, 0),
        8: (0, 255, 0),
        9: (255, 255, 0),      # Middle — cyan
        10: (255, 255, 0),
        11: (255, 255, 0),
        12: (255, 255, 0),
        13: (255, 0, 255),     # Ring — magenta
        14: (255, 0, 255),
        15: (255, 0, 255),
        16: (255, 0, 255),
        17: (255, 0, 0),       # Pinky — blue
        18: (255, 0, 0),
        19: (255, 0, 0),
        20: (255, 0, 0),
    }
    for i, pt in enumerate(pts):
        color = joint_colors[i]
        cv2.circle(frame, pt, 6, color, -1)
        cv2.circle(frame, pt, 6, (0, 0, 0), 1)  # black outline


def _draw_text(frame, text, pos, font, scale, thickness, color):
    """Draw text with a black drop shadow for readability."""
    x, y = pos
    cv2.putText(frame, text, (x + 2, y + 2), font, scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness)


def draw_pointing_finger(frame, cx, cy, size=60):
    """Draw a simple pointing index finger icon at (cx, cy)."""
    # Finger body (vertical rectangle)
    fw, fh = size // 5, size
    x1, y1 = cx - fw // 2, cy - fh
    x2, y2 = cx + fw // 2, cy
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), -1)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
    # Fingertip (circle)
    cv2.circle(frame, (cx, y1), fw // 2 + 2, (0, 200, 255), -1)
    cv2.circle(frame, (cx, y1), fw // 2 + 2, (0, 0, 0), 2)
    # Arrow tip
    cv2.arrowedLine(frame, (cx, y1 - 5), (cx, y1 - size // 2),
                    (0, 200, 255), 3, tipLength=0.4)


def draw_response_icon(frame, gesture, cx, cy, size=80):
    """Draw a simple icon representing a gesture at (cx, cy)."""
    if gesture == ROCK:
        # Filled circle (fist)
        cv2.circle(frame, (cx, cy), size // 2, (0, 0, 255), -1)
        cv2.circle(frame, (cx, cy), size // 2, (0, 0, 180), 3)
        _draw_text(frame, "R", (cx - 12, cy + 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2, (255, 255, 255))
    elif gesture == PAPER:
        # Open rectangle (flat hand)
        x1, y1 = cx - size // 2, cy - size // 2
        x2, y2 = cx + size // 2, cy + size // 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 150, 0), 3)
        _draw_text(frame, "P", (cx - 12, cy + 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2, (255, 255, 255))
    elif gesture == SCISSORS:
        # X shape (two crossed lines)
        d = size // 2
        cv2.line(frame, (cx - d, cy - d), (cx + d, cy + d), (255, 165, 0), 4)
        cv2.line(frame, (cx + d, cy - d), (cx - d, cy + d), (255, 165, 0), 4)
        _draw_text(frame, "S", (cx - 12, cy + size // 2 + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2, (255, 165, 0))


def draw_overlay(frame, label, fingers, timing, confidence, test_mode=False):
    """Render user gesture, bot response, timing breakdown onto the frame.

    Args:
        timing: dict with keys 'capture_ms', 'detect_ms', 'classify_ms', 'total_ms'
    """
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    user_color = COLORS.get(label, (255, 255, 255))

    # ── Top left: USER gesture ──
    _draw_text(frame, "YOU:", (15, 40), font, 0.8, 2, (255, 255, 255))
    _draw_text(frame, label, (15, 85), font, 1.5, 3, user_color)

    # ── Top right: BOT response ──
    response = WINNING_RESPONSE.get(label)
    if response:
        resp_color = COLORS.get(response, (255, 255, 255))
        _draw_text(frame, "BOT:", (w - 220, 40), font, 0.8, 2, (255, 255, 255))
        _draw_text(frame, response, (w - 220, 85), font, 1.5, 3, resp_color)
        # Draw icon
        draw_response_icon(frame, response, w - 110, 160, size=80)
    else:
        # INVALID — draw pointing finger
        _draw_text(frame, "SHOW A", (w - 220, 40), font, 0.7, 2, (0, 200, 255))
        _draw_text(frame, "GESTURE!", (w - 220, 75), font, 0.7, 2, (0, 200, 255))
        draw_pointing_finger(frame, w - 110, 200, size=60)

    # ── Bottom left: per-step timing breakdown ──
    info_y = h - 120
    info_scale = 0.55
    info_thick = 1
    lines = [
        f"Capture:    {timing['capture_ms']:5.1f} ms",
        f"Detection:  {timing['detect_ms']:5.1f} ms",
        f"Classify:   {timing['classify_ms']:5.1f} ms",
        f"Total:      {timing['total_ms']:5.1f} ms",
        f"Conf: {confidence:.2f}   Fingers: {fingers}",
    ]
    if test_mode:
        lines.append("TEST MODE  [r/p/s/n to log]")

    for i, line in enumerate(lines):
        ly = info_y + i * 22
        cv2.putText(frame, line, (12, ly + 1), font, info_scale, (0, 0, 0), info_thick + 1)
        cv2.putText(frame, line, (10, ly), font, info_scale, (255, 255, 255), info_thick)

    return frame


# ─────────────────────────────────────────────────────────────────────
# 6. LATENCY TRACKER
#    Measures per-frame pipeline latency and maintains a rolling
#    average for the overlay display.
# ─────────────────────────────────────────────────────────────────────

class LatencyTracker:
    """Tracks per-frame latency with a rolling average window."""

    def __init__(self, window=30):
        self._history = deque(maxlen=window)
        self._t0 = None

    def start(self):
        """Call at the very start of frame processing."""
        self._t0 = time.perf_counter()

    def stop(self):
        """Call after classification is complete.  Returns ms elapsed."""
        elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
        self._history.append(elapsed_ms)
        return elapsed_ms

    @property
    def avg_ms(self):
        return sum(self._history) / len(self._history) if self._history else 0.0


# ─────────────────────────────────────────────────────────────────────
# 7. CSV TEST LOGGER
#    In test mode, each keypress records: timestamp, predicted label,
#    ground-truth label, latency, confidence, and finger state.
# ─────────────────────────────────────────────────────────────────────

class TestLogger:
    """Logs classification results to a CSV for accuracy analysis."""

    FIELDNAMES = [
        "timestamp", "predicted", "ground_truth",
        "latency_ms", "confidence", "fingers",
    ]

    def __init__(self, path="rps_test_log.csv"):
        self.path = path
        file_exists = os.path.isfile(path)
        self._file = open(path, "a", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDNAMES)
        if not file_exists:
            self._writer.writeheader()
        self.count = 0
        self.correct = 0

    def log(self, predicted, ground_truth, latency_ms, confidence, fingers):
        self._writer.writerow({
            "timestamp":    datetime.now().isoformat(timespec="milliseconds"),
            "predicted":    predicted,
            "ground_truth": ground_truth,
            "latency_ms":   f"{latency_ms:.2f}",
            "confidence":   f"{confidence:.3f}",
            "fingers":      str(fingers),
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
        description="ME-4405 RPS CV Pipeline — Subsystem Demo 1"
    )
    parser.add_argument(
        "--test", action="store_true",
        help="Enable test/logging mode (press r/p/s/n to record ground truth)"
    )
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Camera index (default: 0)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.6,
        help="Minimum MediaPipe confidence threshold (default: 0.6)"
    )
    parser.add_argument(
        "--csv", type=str, default="rps_test_log.csv",
        help="CSV output path for test mode (default: rps_test_log.csv)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # --- Initialise components ---
    print("[INIT] Opening camera...")
    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        raise RuntimeError("Cannot open camera")
    # Allow camera to warm up
    time.sleep(1)

    print("[INIT] Loading MediaPipe Hands model...")
    detector = HandDetector(
        min_detection_conf=args.conf,
        min_tracking_conf=args.conf,
    )

    logger = TestLogger(args.csv) if args.test else None

    if args.test:
        print(f"[TEST] Logging to {args.csv}")
        print("[TEST] Press r/p/s/n to record ground truth for current frame")

    print("[INIT] Pipeline ready.  Press 'q' or ESC to quit.")
    print("       Press 'd' to dump debug info, 'f' to freeze/unfreeze frame.\n")

    # State for the current frame's classification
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

            # --- Grab frame (skip if frozen) ---
            if not frozen:
                t0 = time.perf_counter()
                grabbed, frame = cam.read()
                if not grabbed or frame is None:
                    continue
                t_capture = time.perf_counter()

                # --- MediaPipe landmark extraction ---
                landmarks, handedness, confidence = detector.process(frame)
                t_detect = time.perf_counter()

                # --- Gesture classification ---
                label, fingers = classify_gesture(
                    landmarks, handedness, confidence, conf_threshold=args.conf
                )
                t_classify = time.perf_counter()

                # --- Per-step timing (ms) ---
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

            # --- Draw hand skeleton ---
            draw_hand_landmarks(frame, current_landmarks)

            # --- Draw debug curl ratios (always visible, right side) ---
            h, w = frame.shape[:2]
            font = cv2.FONT_HERSHEY_SIMPLEX
            debug_x = w - 260
            debug_y = h - 160
            cv2.putText(frame, "CURL RATIOS (>0.7=ext)", (debug_x, debug_y - 5),
                        font, 0.45, (0, 0, 0), 2)
            cv2.putText(frame, "CURL RATIOS (>0.7=ext)", (debug_x, debug_y - 5),
                        font, 0.45, (0, 255, 255), 1)
            for i, (name, val) in enumerate(current_ratios.items()):
                color = (0, 255, 0) if val > 0.7 else (0, 0, 255)
                bar_len = int(val * 100)
                line_y = debug_y + 18 + i * 22
                txt = f"{name:6s}: {val:.3f}"
                cv2.putText(frame, txt, (debug_x, line_y), font, 0.45, (0, 0, 0), 2)
                cv2.putText(frame, txt, (debug_x, line_y), font, 0.45, color, 1)
                # Bar
                bar_x = debug_x + 130
                cv2.rectangle(frame, (bar_x, line_y - 10), (bar_x + bar_len, line_y), color, -1)
                # Threshold line at 0.7
                thresh_x = bar_x + 70
                cv2.line(frame, (thresh_x, line_y - 12), (thresh_x, line_y + 2), (255, 255, 255), 1)

            if frozen:
                cv2.putText(frame, "FROZEN (f=unfreeze, d=dump)", (15, h - 10),
                            font, 0.6, (0, 0, 0), 3)
                cv2.putText(frame, "FROZEN (f=unfreeze, d=dump)", (15, h - 10),
                            font, 0.6, (0, 0, 255), 2)

            # --- Draw overlay onto frame ---
            display = draw_overlay(
                frame, current_label, current_fingers,
                current_timing, current_conf,
                test_mode=args.test,
            )
            cv2.imshow("ME-4405 RPS Demo", display)

            # --- Handle keypresses ---
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):   # q or ESC
                break

            if key == ord("f"):
                frozen = not frozen
                if frozen:
                    frozen_frame = frame.copy()
                    print("[FREEZE] Frame frozen. Press 'd' to dump, 'f' to unfreeze.")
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
                    ext = "EXTENDED" if val > 0.7 else "curled"
                    print(f"    {name:6s}: {val:.4f}  ({ext})")
                print(f"  Landmarks (21 points):")
                for idx, lm in enumerate(current_landmarks):
                    print(f"    [{idx:2d}] x={lm[0]:.4f}  y={lm[1]:.4f}  z={lm[2]:.4f}")
                print(f"{'='*60}")
                print("  ^ Copy the above and paste it to share debug info.\n")

            if args.test and key in KEY_MAP:
                gt = KEY_MAP[key]
                logger.log(
                    current_label, gt,
                    current_timing["total_ms"], current_conf, current_fingers,
                )
                match = "OK" if current_label == gt else "MISS"
                print(
                    f"[LOG] pred={current_label:8s}  gt={gt:8s}  "
                    f"{match}  lat={current_timing['total_ms']:.1f}ms  "
                    f"conf={current_conf:.2f}  "
                    f"running acc={logger.accuracy:.1f}%  "
                    f"({logger.count} samples)"
                )

    except KeyboardInterrupt:
        print("\n[EXIT] Interrupted by user.")

    finally:
        # --- Cleanup ---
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
