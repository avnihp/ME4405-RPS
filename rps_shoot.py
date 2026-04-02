#!/usr/bin/env python3
"""
ME-4405 Mechatronics — RPS Shoot Demo
======================================
Two-hand "Rock, Paper, Scissors, SHOOT!" mode.

The user holds one hand palm-up (the base) and pumps a fist with
the other hand.  After three pumps the system captures the gesture
on "shoot" and displays the winning response.

Usage:
    python rps_shoot.py
    python rps_shoot.py --camera 1

Controls:
    q / ESC     Quit
    SPACE       Reset (go back to waiting)
"""

import argparse
import os
import time
import urllib.request
from collections import deque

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
    print("[INIT] Downloading hand_landmarker.task ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"[INIT] Saved to {MODEL_PATH}")
    return MODEL_PATH


# ─────────────────────────────────────────────────────────────────────
# HAND DETECTOR (2 hands)
# ─────────────────────────────────────────────────────────────────────

class HandDetector:
    def __init__(self, min_detection_conf=0.6, min_tracking_conf=0.6):
        model_path = ensure_model()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=min_detection_conf,
            min_hand_presence_confidence=min_tracking_conf,
        )
        self._landmarker = HandLandmarker.create_from_options(options)

    def process(self, frame_bgr):
        """Return list of (landmarks, handedness, confidence) for each hand."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        results = self._landmarker.detect(mp_image)

        hands = []
        if results.hand_landmarks:
            for i, hand in enumerate(results.hand_landmarks):
                lm = [(l.x, l.y, l.z) for l in hand]
                cat = results.handedness[i][0]
                hands.append((lm, cat.category_name, cat.score))
        return hands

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

WINNING_RESPONSE = {
    ROCK: PAPER,
    PAPER: SCISSORS,
    SCISSORS: ROCK,
}

COLORS = {
    ROCK:     (0, 0, 255),
    PAPER:    (0, 200, 0),
    SCISSORS: (255, 165, 0),
    INVALID:  (128, 128, 128),
}


# ─────────────────────────────────────────────────────────────────────
# GESTURE CLASSIFIER (same as rps_demo.py)
# ─────────────────────────────────────────────────────────────────────

def _dist(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2) ** 0.5


def _is_finger_extended(landmarks, mcp, pip, dip, tip):
    wrist = landmarks[WRIST]
    lm_mcp, lm_pip, lm_tip = landmarks[mcp], landmarks[pip], landmarks[tip]
    return (_dist(lm_tip, lm_mcp) > _dist(lm_pip, lm_mcp) and
            _dist(lm_tip, wrist) > _dist(lm_pip, wrist))


def _is_thumb_extended(landmarks):
    tip = landmarks[THUMB_TIP]
    ip = landmarks[THUMB_IP]
    wrist = landmarks[WRIST]
    palm = landmarks[MIDDLE_MCP]
    return _dist(tip, wrist) > _dist(ip, wrist) and _dist(tip, palm) > _dist(ip, palm)


def finger_state(landmarks):
    """Return [thumb, index, middle, ring, pinky] (1=up, 0=down)."""
    f = [0] * 5
    f[0] = 1 if _is_thumb_extended(landmarks) else 0
    f[1] = 1 if _is_finger_extended(landmarks, INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP) else 0
    f[2] = 1 if _is_finger_extended(landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP) else 0
    f[3] = 1 if _is_finger_extended(landmarks, RING_MCP, RING_PIP, RING_DIP, RING_TIP) else 0
    f[4] = 1 if _is_finger_extended(landmarks, PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP) else 0
    return f


def classify_from_fingers(fingers):
    """Map finger state to gesture label."""
    four = sum(fingers[1:])
    if four == 0:
        return ROCK
    elif four == 4 and fingers[0] == 1:
        return PAPER
    elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0:
        return SCISSORS
    return INVALID


def is_open_palm(landmarks):
    """Check if hand is an open palm (all 5 fingers extended)."""
    f = finger_state(landmarks)
    return sum(f) >= 4


def is_fist(landmarks):
    """Check if hand is a fist (all 4 non-thumb fingers curled)."""
    f = finger_state(landmarks)
    return sum(f[1:]) == 0


# ─────────────────────────────────────────────────────────────────────
# PUMP TRACKER
# Detects the up-down pumping motion of the active hand by tracking
# direction reversals of the wrist y-coordinate.
# ─────────────────────────────────────────────────────────────────────

class PumpTracker:
    """Tracks wrist pumping and fires when 3 pumps are done."""

    PUMPS_NEEDED = 3
    # Minimum y movement (normalized) to count as a direction change
    MIN_DELTA = 0.03
    # After pumps done, hand must be stable for this many frames
    STABLE_FRAMES = 8

    def __init__(self):
        self.reset()

    def reset(self):
        self.pump_count = 0
        self.last_y = None
        self.direction = 0       # +1 = moving down, -1 = moving up (y increases downward)
        self.stable_count = 0
        self.fired = False
        self._peak_y = None
        self._valley_y = None

    def update(self, wrist_y):
        """Feed in the wrist y-coordinate each frame.

        Returns True on the frame where 'SHOOT' should fire.
        """
        if self.fired:
            return False

        if self.last_y is None:
            self.last_y = wrist_y
            return False

        delta = wrist_y - self.last_y

        # Detect direction changes (pump = one full down-up cycle)
        if abs(delta) > self.MIN_DELTA:
            new_dir = 1 if delta > 0 else -1
            if self.direction != 0 and new_dir != self.direction:
                # Direction reversed — half-pump
                self.pump_count += 0.5
            self.direction = new_dir
            self.stable_count = 0
        else:
            self.stable_count += 1

        self.last_y = wrist_y

        # After enough pumps, wait for hand to stabilize = "SHOOT"
        if self.pump_count >= self.PUMPS_NEEDED and self.stable_count >= self.STABLE_FRAMES:
            self.fired = True
            return True

        return False


# ─────────────────────────────────────────────────────────────────────
# DRAWING HELPERS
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


def draw_hand(frame, landmarks, color=(255, 255, 255)):
    if landmarks is None:
        return
    h, w = frame.shape[:2]
    pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], color, 2)
    for pt in pts:
        cv2.circle(frame, pt, 5, color, -1)
        cv2.circle(frame, pt, 5, (0, 0, 0), 1)


def _draw_text(frame, text, pos, scale, thickness, color):
    x, y = pos
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, (x + 2, y + 2), font, scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness)


# ─────────────────────────────────────────────────────────────────────
# STATE MACHINE
# ─────────────────────────────────────────────────────────────────────
# WAITING  → looking for two hands: one open palm, one fist
# PUMPING  → tracking the fist pumping up and down
# SHOOT    → pumps done, classify the gesture, show result
# RESULT   → display result for a few seconds, then reset

STATE_WAITING = "WAITING"
STATE_PUMPING = "PUMPING"
STATE_SHOOT   = "SHOOT"
STATE_RESULT  = "RESULT"

RESULT_DISPLAY_SECS = 3.0


# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="ME-4405 RPS Shoot Demo")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.6)
    return parser.parse_args()


def identify_hands(hands):
    """From a list of detected hands, find the base (open palm) and active (fist).

    Returns (base_landmarks, active_landmarks) or (None, None).
    """
    if len(hands) < 2:
        return None, None

    # Try each pair combination
    for i in range(len(hands)):
        for j in range(len(hands)):
            if i == j:
                continue
            lm_i, _, _ = hands[i]
            lm_j, _, _ = hands[j]
            if is_open_palm(lm_i) and is_fist(lm_j):
                return lm_i, lm_j
    return None, None


def main():
    args = parse_args()

    print("[INIT] Opening camera...")
    cam = cv2.VideoCapture(args.camera)
    if not cam.isOpened():
        raise RuntimeError("Cannot open camera")
    time.sleep(1)

    print("[INIT] Loading MediaPipe Hands model (2 hands)...")
    detector = HandDetector(
        min_detection_conf=args.conf,
        min_tracking_conf=args.conf,
    )

    state = STATE_WAITING
    pump_tracker = PumpTracker()
    result_label = INVALID
    result_fingers = [0] * 5
    result_time = 0.0
    active_landmarks = None

    # Timing
    timing = {"capture_ms": 0, "detect_ms": 0, "classify_ms": 0, "total_ms": 0}

    print("[INIT] Ready. Show two hands: one palm up, one fist. Then pump!")
    print("       Press 'q'/ESC to quit, SPACE to reset.\n")

    try:
        while True:
            t_start = time.perf_counter()

            # --- Capture ---
            t0 = time.perf_counter()
            grabbed, frame = cam.read()
            if not grabbed or frame is None:
                continue
            t_capture = time.perf_counter()

            h, w = frame.shape[:2]

            # --- Detection ---
            hands = detector.process(frame)
            t_detect = time.perf_counter()

            # --- State machine ---
            t_class_start = time.perf_counter()

            if state == STATE_WAITING:
                # Look for two hands: one open palm, one fist
                base_lm, act_lm = identify_hands(hands)
                if base_lm is not None and act_lm is not None:
                    state = STATE_PUMPING
                    pump_tracker.reset()
                    active_landmarks = act_lm
                    # Draw both hands
                    draw_hand(frame, base_lm, (0, 200, 0))
                    draw_hand(frame, act_lm, (0, 128, 255))
                else:
                    # Draw whatever hands we see
                    for lm, _, _ in hands:
                        draw_hand(frame, lm)

                # Instruction overlay
                _draw_text(frame, "Show two hands:", (w // 2 - 200, h // 2 - 30),
                           0.9, 2, (255, 255, 255))
                _draw_text(frame, "Palm up + Fist", (w // 2 - 180, h // 2 + 20),
                           0.9, 2, (0, 200, 255))

            elif state == STATE_PUMPING:
                # Find the active hand (track it across frames)
                # Re-identify each frame in case hands move
                base_lm, act_lm = identify_hands(hands)

                if base_lm is None or act_lm is None:
                    # If we lose the two-hand setup, check if active hand
                    # has changed gesture (might be mid-shoot)
                    # Give a few frames grace before resetting
                    if len(hands) >= 2:
                        # Two hands but neither matches base+fist pattern
                        # The active hand might have opened = shoot!
                        # Find which hand was the base (open palm)
                        for lm, _, _ in hands:
                            if is_open_palm(lm):
                                base_lm = lm
                                break
                        for lm, _, _ in hands:
                            if lm is not base_lm:
                                act_lm = lm
                                break

                if act_lm is not None:
                    active_landmarks = act_lm
                    wrist_y = act_lm[WRIST][1]  # normalized y
                    shoot = pump_tracker.update(wrist_y)

                    if shoot:
                        state = STATE_SHOOT
                    else:
                        # Draw hands
                        if base_lm is not None:
                            draw_hand(frame, base_lm, (0, 200, 0))
                        draw_hand(frame, act_lm, (0, 128, 255))

                        # Show pump progress
                        pumps_done = int(pump_tracker.pump_count)
                        bar = "o " * pumps_done + ". " * (3 - pumps_done)
                        _draw_text(frame, f"Pumping: {bar}", (15, 40),
                                   0.8, 2, (0, 200, 255))
                        _draw_text(frame, f"({pumps_done}/3)", (15, 75),
                                   0.7, 2, (255, 255, 255))
                else:
                    # Lost both hands — reset
                    state = STATE_WAITING
                    pump_tracker.reset()
                    _draw_text(frame, "Hands lost - resetting...", (15, 40),
                               0.8, 2, (0, 0, 255))

            if state == STATE_SHOOT:
                # Classify the active hand's gesture
                if active_landmarks is not None:
                    result_fingers = finger_state(active_landmarks)
                    result_label = classify_from_fingers(result_fingers)
                else:
                    result_label = INVALID
                    result_fingers = [0] * 5

                result_time = time.time()
                state = STATE_RESULT
                print(f"[SHOOT] You threw: {result_label}  fingers={result_fingers}")

            if state == STATE_RESULT:
                # Show result for a few seconds
                elapsed = time.time() - result_time
                remaining = RESULT_DISPLAY_SECS - elapsed

                # Draw all visible hands
                for lm, _, _ in hands:
                    draw_hand(frame, lm)

                # User's gesture — top left
                user_color = COLORS.get(result_label, (255, 255, 255))
                _draw_text(frame, "YOU:", (15, 50), 0.9, 2, (255, 255, 255))
                _draw_text(frame, result_label, (15, 100), 2.0, 4, user_color)

                # Bot response — top right
                response = WINNING_RESPONSE.get(result_label)
                if response:
                    resp_color = COLORS.get(response, (255, 255, 255))
                    _draw_text(frame, "BOT:", (w - 280, 50), 0.9, 2, (255, 255, 255))
                    _draw_text(frame, response, (w - 280, 100), 2.0, 4, resp_color)
                else:
                    _draw_text(frame, "INVALID!", (w - 280, 100), 1.5, 3, (0, 0, 255))

                # Countdown to reset
                _draw_text(frame, f"Reset in {remaining:.1f}s  (SPACE=now)",
                           (15, h - 30), 0.6, 1, (200, 200, 200))

                if elapsed >= RESULT_DISPLAY_SECS:
                    state = STATE_WAITING
                    pump_tracker.reset()

            t_classify = time.perf_counter()

            # --- Timing ---
            timing = {
                "capture_ms":  (t_capture - t0) * 1000,
                "detect_ms":   (t_detect - t_capture) * 1000,
                "classify_ms": (t_classify - t_class_start) * 1000,
                "total_ms":    (t_classify - t_start) * 1000,
            }

            # Timing overlay — bottom left
            info_y = h - 120 if state != STATE_RESULT else h - 80
            for i, (k, v) in enumerate(timing.items()):
                label = k.replace("_ms", "").capitalize()
                line = f"{label}: {v:5.1f} ms"
                ly = info_y + i * 20
                cv2.putText(frame, line, (12, ly + 1), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 0), 2)
                cv2.putText(frame, line, (10, ly), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1)

            # State indicator — bottom right
            state_color = {
                STATE_WAITING: (128, 128, 128),
                STATE_PUMPING: (0, 200, 255),
                STATE_SHOOT:   (0, 255, 0),
                STATE_RESULT:  (0, 255, 0),
            }
            cv2.circle(frame, (w - 20, h - 20), 10, state_color.get(state, (255,255,255)), -1)

            cv2.imshow("ME-4405 RPS Shoot", frame)

            # --- Keys ---
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                state = STATE_WAITING
                pump_tracker.reset()
                print("[RESET] Back to waiting.")

    except KeyboardInterrupt:
        print("\n[EXIT] Interrupted.")

    finally:
        cam.release()
        detector.close()
        cv2.destroyAllWindows()
        print("[EXIT] Done.")


if __name__ == "__main__":
    main()
