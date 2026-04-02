# ME-4405 Mechatronics — Rock-Paper-Scissors CV Pipeline

Computer vision system that detects Rock, Paper, and Scissors hand gestures in real time using a webcam. Built with OpenCV and MediaPipe for the ME-4405 Mechatronics course.

**Hardware:** Logitech C270 (720p, 30fps) + Laptop (Intel i9)


## How It Works

1. **MediaPipe HandLandmarker** extracts 21 (x, y, z) hand joint positions from each video frame.
2. A **heuristic classifier** computes curl ratios (straight-line distance / chain distance along each finger's bones) to determine which fingers are extended or curled.
3. The finger state maps to a gesture: Rock (fist), Paper (open hand), Scissors (V-sign).
4. The system responds with the winning counter-move in real time.

No ML is used for gesture classification — it's all geometry on the landmark positions.


## Files

### Main Scripts

| File | Description |
|---|---|
| `rps_demo.py` | **Primary demo.** Live gesture classification using landmark heuristics with strict finger-count rules. Shows hand skeleton, curl ratio bars, timing breakdown, and bot counter-move. Supports `--test` mode for logging to CSV. |
| `rps_test_heuristic.py` | **Relaxed heuristic tester.** Same landmark-only approach but with forgiving rules: Rock allows thumb poking out (extended <= 1), Scissors allows a third finger (extended 2-3 with index+middle up), Paper accepts 4+ fingers. Logs curl ratios per-sample to CSV for threshold analysis. |
| `rps_gesture.py` | **MediaPipe Gesture Recognizer** version. Uses the pre-trained `gesture_recognizer.task` model with a landmark heuristic fallback (hybrid). Maps `Closed_Fist` -> Rock, `Open_Palm` -> Paper, `Victory` -> Scissors. Supports custom-trained models via `--model`. |
| `rps_shoot.py` | **Two-hand "Shoot" mode.** Detects two hands (one open palm base, one pumping fist), counts 3 pump cycles, then classifies the gesture on "shoot." State machine: WAITING -> PUMPING -> SHOOT -> RESULT. |

### Utilities

| File | Description |
|---|---|
| `cam_test.py` | Quick camera sanity check — opens camera 0, shows 5 seconds of video, reports frame count. |
| `curl_debug.py` | Guided curl ratio diagnostic. Prompts you to show each gesture for 8 seconds while it records curl ratios across angles. Prints min/max/avg per finger per gesture for threshold calibration. |
| `rps_train_custom.py` | Trains a custom gesture recognizer using MediaPipe Model Maker on the `rps_data_sample/` dataset. Exports a `.task` model file for use with `rps_gesture.py --model`. Requires `pip install mediapipe-model-maker`. |

### Models

| File | Description |
|---|---|
| `hand_landmarker.task` | MediaPipe HandLandmarker model (~7.5 MB). Extracts 21 hand landmarks. Auto-downloaded on first run if missing. |
| `gesture_recognizer.task` | MediaPipe GestureRecognizer model (~8 MB). Pre-trained canned gestures. Used by `rps_gesture.py`. |

### Data

| Path | Description |
|---|---|
| `rps_data_sample/` | Training images organized by class: `rock/`, `paper/`, `scissors/`, `none/`. Used by `rps_train_custom.py`. |
| `rps_heuristic_log.csv` | Test log from `rps_test_heuristic.py` — includes predicted label, ground truth, correctness, latency, confidence, finger state, and all 5 curl ratios per sample. |
| `rps_gesture_log.csv` | Test log from `rps_gesture.py`. |


## Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the landmark heuristic demo (recommended starting point)

```bash
python rps_demo.py
```

### Run the relaxed heuristic tester with logging

```bash
python rps_test_heuristic.py --test
```

Press `r`, `p`, `s`, or `n` to log what gesture you're actually showing. The CSV saves curl ratios for every logged sample so you can analyze detection boundaries.

### Run the Gesture Recognizer version

```bash
python rps_gesture.py
```

### Run the two-hand shoot mode

```bash
python rps_shoot.py
```

### Calibrate curl thresholds

```bash
python curl_debug.py
```

Shows each gesture for 8 seconds, records curl ratios at different angles, and prints a summary table.

### Train a custom model

```bash
pip install mediapipe-model-maker
python rps_train_custom.py --epochs 15
python rps_gesture.py --model exported_model/gesture_recognizer.task
```


## Controls (all scripts)

| Key | Action |
|---|---|
| `q` / `ESC` | Quit |
| `d` | Dump debug info (curl ratios + landmarks) to terminal |
| `f` | Freeze/unfreeze frame |
| `r` | (test mode) Log ground truth = ROCK |
| `p` | (test mode) Log ground truth = PAPER |
| `s` | (test mode) Log ground truth = SCISSORS |
| `n` | (test mode) Log ground truth = INVALID |


## Classification Rules

### Strict (`rps_demo.py`)

Uses curl ratio thresholds (extended > 0.78, curled < 0.72) on each finger individually:

- **Rock:** All 4 non-thumb fingers curled (thumb ignored — it reads ~0.83 even in a fist)
- **Paper:** All 5 fingers extended (thumb included)
- **Scissors:** Index + middle extended, ring + pinky curled

### Relaxed (`rps_test_heuristic.py`)

Counts total extended fingers (extended > 0.80 threshold):

- **Rock:** Total extended <= 1 (allows thumb poking out)
- **Scissors:** Index AND middle extended, total extended is 2 or 3 (allows thumb/pinky drift)
- **Paper:** Total extended >= 4 (allows thumb not fully extending)


## CSV Log Format (`rps_test_heuristic.py`)

```
timestamp, predicted, ground_truth, correct, latency_ms, confidence,
fingers, thumb_curl, index_curl, middle_curl, ring_curl, pinky_curl
```

Each curl ratio is 0.0-1.0 where ~0.85-1.0 = extended and ~0.3-0.5 = curled.


## Requirements

- Python 3.9+
- OpenCV (`opencv-python >= 4.8.0`)
- MediaPipe (`mediapipe >= 0.10.9`)
- PySerial (`pyserial >= 3.5`) — for future Arduino/serial integration
