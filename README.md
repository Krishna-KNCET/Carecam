<div align="center">

# CareCam AI

**Real-time human activity and patient-safety monitoring built on a dual YOLOv8 pipeline**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Backend-000000?style=flat-square&logo=flask&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-6E44FF?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-ComputerVision-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Twilio](https://img.shields.io/badge/Twilio-WhatsApp%20Alerts-F22F46?style=flat-square&logo=twilio&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active%20Development-yellow?style=flat-square)

</div>

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Core Components](#core-components)
4. [Detection Pipeline](#detection-pipeline)
5. [Tech Stack](#tech-stack)
6. [Project Structure](#project-structure)
7. [Getting Started](#getting-started)
8. [Configuration Reference](#configuration-reference)
9. [REST API Reference](#rest-api-reference)
10. [Detection Classes](#detection-classes)
11. [Running the System](#running-the-system)
12. [Use Cases](#use-cases)
13. [Engineering Notes](#engineering-notes)
14. [Authors](#authors)

---

## Overview

CareCam AI is a computer-vision surveillance pipeline that watches a live camera feed and classifies human activity in real time. It runs **two independently trained YOLOv8 models in parallel**:

- a **safety model**, tuned for critical events such as falling, throwing, and drowsiness
- an **activity model**, tuned for a broader set of everyday behaviors

When a detection crosses a configurable confidence threshold for a class marked as abnormal, the system saves a face-blurred snapshot and dispatches an alert over WhatsApp (via Twilio) and/or a desktop notification. The whole pipeline is served through a Flask dashboard with a live MJPEG video stream.

The repository contains two implementations of the same idea, at different stages of maturity:

| Entry point | Description |
|---|---|
| `app.py` + `run.py` | Current architecture — threaded `DetectionEngine` class, dual-model inference, Flask REST API, browser dashboard |
| `carecam.py` | Earlier single-model prototype — OpenCV window, direct-call alerting, no web layer |

---

## Architecture

```mermaid
flowchart LR
    A["Webcam\ncv2.VideoCapture"] --> B["Frame Skip\nSampler"]
    B --> C1["Safety Model\nYOLOv8 (best.pt)"]
    B --> C2["Activity Model\nYOLOv8 (best(3).pt)"]
    C1 --> D["Detection Merge\n+ NMS (IOU)"]
    C2 --> D
    D --> E{"Abnormal class\n+ confidence gate"}
    E -->|Yes, cooldown elapsed| F["Alert Engine"]
    E -->|No| G["Annotated Frame\nBuffer"]
    F --> H["Face Blur\nHaar Cascade"]
    H --> I["Snapshot saved\ncaptured_images/"]
    F --> J["Desktop Notify\n+ WhatsApp (Twilio)"]
    D --> G
    G --> K["MJPEG Stream\nFlask /video_feed"]
    K --> L["Browser Dashboard"]
```

Every incoming frame is optionally skipped for throughput, then run through both models in `combined` mode (the default) or a single model when switched to `safety`/`activity` mode via the API. Bounding boxes are colored green for normal detections and red for classes flagged as abnormal. An abnormal detection triggers the alert path only once per cooldown window, preventing alert flooding on sustained events.

---

## Core Components

| File | Responsibility |
|---|---|
| `app.py` | Flask app + `DetectionEngine`: loads both models, runs the threaded capture/inference loop, exposes the REST API and MJPEG stream |
| `run.py` | Production entry point — imports `app` and starts the Flask dev server |
| `carecam.py` | Standalone single-model CLI prototype using `cv2.imshow`, alerts fired inline per detection |
| `notifier.py` | Twilio WhatsApp integration, Imgur image upload, desktop notifications via `plyer` |
| `utils.py` | Haar-cascade face blurring for privacy, internet-reachability check |
| `config.json` | Central runtime configuration — model paths, thresholds, camera settings, alert behavior |
| `data.yaml` | YOLO dataset definition used to train the two models |
| `haarcascade_frontalface_default.xml` | OpenCV cascade classifier used to anonymize faces before saving a snapshot |
| `requirements.txt` | Python dependencies |
| `models/` | Trained weight files referenced by `config.json` (`best.pt`, `best(3).pt`) |
| `templates/`, `static/` | Flask dashboard markup, styling, and client-side JS |
| `runs/detect/train4/weights/` | Ultralytics training run artifacts |

---

## Detection Pipeline

Key implementation details worth knowing before you configure or extend the engine:

- **Dual-threshold design** — each model has an independent *draw* threshold (what gets boxed on screen) and *alert* threshold (what triggers a notification), so you can visualize borderline detections without spamming alerts.
- **Frame skipping** — `frame_skip` in `config.json` controls how many captured frames are read before one is sent through inference, trading latency for throughput.
- **Class-scoped alerting** — `safety_alert_classes` and `activity_alert_classes` let each model flag a different subset of its own label space as "abnormal"; if `activity_alert_classes` is empty, every class the activity model knows is treated as alert-worthy.
- **Cooldown gate** — `alert_cooldown_seconds` prevents a sustained event (e.g., a person lying on the floor) from firing an alert on every frame.
- **Privacy-first snapshots** — before a frame is written to disk, `blur_faces()` runs a Haar-cascade pass and Gaussian-blurs any detected faces.
- **Offline-aware alerting** — `is_internet_available()` checks connectivity via a raw socket probe to `8.8.8.8:53` before attempting delivery, so alert dispatch fails gracefully offline.
- **Camera backend fallback** — the engine tries the configured OpenCV backend (`dshow` by default) and falls back to the platform default if the capture device fails to open.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Inference | YOLOv8 (Ultralytics), OpenCV |
| Backend | Flask, Python `threading` |
| Alerting | Twilio WhatsApp API, Imgur upload API, `plyer` desktop notifications |
| Configuration | `config.json` for runtime parameters, `.env` (via `python-dotenv`) for secrets |
| Frontend | HTML / CSS / JS served through Flask templates, MJPEG streaming (no client-side polling library) |

---

## Project Structure

```
Carecam/
├── app.py                              # Flask app + DetectionEngine
├── run.py                              # Production entry point
├── carecam.py                          # Standalone single-model prototype
├── notifier.py                         # Twilio / Imgur / desktop notifications
├── utils.py                            # Face blurring, connectivity check
├── config.json                         # Runtime configuration
├── data.yaml                           # YOLO dataset definition
├── haarcascade_frontalface_default.xml # Face detection cascade
├── requirements.txt
├── yolov8n.pt / yolov8s.pt             # Base Ultralytics checkpoints
├── models/                             # Fine-tuned safety/activity weights
├── runs/detect/train4/weights/         # Training run artifacts
├── templates/                          # Dashboard HTML
└── static/                             # Dashboard CSS/JS
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- A connected webcam
- Twilio account (optional, for WhatsApp alerts) and an Imgur client ID (optional, for hosting alert images)

### Installation

```bash
git clone https://github.com/Krishna-KNCET/Carecam.git
cd Carecam

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
pip install python-dotenv     # required by notifier.py, not currently pinned
```

### Environment variables

`notifier.py` reads secrets from a `.env` file rather than `config.json`. Create one at the project root:

```env
IMGUR_CLIENT_ID=your_imgur_client_id
TWILIO_ACCOUNT_SID=your_twilio_sid
TWILIO_AUTH_TOKEN=your_twilio_auth_token
TWILIO_FROM=whatsapp:+14155238886
TWILIO_TO=whatsapp:+1XXXXXXXXXX
```

### Model weights

`config.json` points to `models/best.pt` (safety) and `models/best(3).pt` (activity). Confirm these exist after cloning — if they're absent, either train your own using `data.yaml` or supply pre-trained weights before starting the app; `DetectionEngine` raises `RuntimeError` on startup if either path is missing.

---

## Configuration Reference

`config.json` keys read by `app.py`:

| Key | Default | Purpose |
|---|---|---|
| `safety_model_weights` | `models/best.pt` | Path to the safety-event model |
| `activity_model_weights` | `models/best(3).pt` | Path to the activity model |
| `confidence_threshold` | `0.4` | Fallback confidence for any threshold not explicitly set |
| `draw_confidence_threshold` | `= confidence_threshold` | Minimum confidence to draw a bounding box |
| `safety_alert_confidence_threshold` | `= confidence_threshold` | Minimum confidence for a safety-class alert |
| `activity_alert_confidence_threshold` | `= confidence_threshold` | Minimum confidence for an activity-class alert |
| `iou_threshold` | `0.45` | NMS IOU threshold passed to `model.predict()` |
| `frame_skip` | `2` | Run inference every Nth captured frame |
| `alert_cooldown_seconds` | `5` | Minimum gap between two consecutive alerts |
| `camera_index` | `0` | OpenCV device index |
| `camera_backend` | `dshow` | OpenCV capture backend (`dshow`, `msmf`, `default`) |
| `safety_alert_classes` | `["falling", "throwing", "drowsy"]` | Safety-model classes treated as abnormal |
| `activity_alert_classes` | `[]` | Activity-model classes treated as abnormal (empty = all) |
| `save_dir` | `captured_images` | Where alert snapshots are written |

> Secrets (Twilio SID/token, phone numbers) should live in `.env`, not `config.json` — see [Engineering Notes](#engineering-notes).

---

## REST API Reference

Exposed by `app.py`:

| Method | Endpoint | Response |
|---|---|---|
| `GET` | `/` | Renders the dashboard (`templates/index.html`) |
| `GET` | `/video_feed` | MJPEG stream, `multipart/x-mixed-replace` |
| `GET` | `/stats` | `{ total_detections, abnormal_events, alerts_sent }` |
| `GET` | `/state` | `{ mode, latest_alert_message, latest_alert_time, latest_alert_id }` |
| `GET` | `/model_info` | Model paths, class lists, and active thresholds |
| `POST` | `/set_mode/<mode>` | Switches inference mode — `safety`, `activity`, or `combined` |

---

## Detection Classes

Defined in `data.yaml` and shared across both models' label space:

`falling` · `running` · `throwing` · `drowsy` · `walking` · `calling` · `clapping` · `cycling` · `dancing` · `drinking` · `eating` · `fighting` · `hugging` · `laughing` · `listening_to_music` · `sitting` · `sleeping` · `texting` · `using_laptop`

By default, only `falling`, `throwing`, and `drowsy` are wired to the safety alert path; everything else is available for the activity model to draw and classify, and can be promoted to an alert class via `activity_alert_classes` in `config.json`.

---

## Running the System

**Web dashboard (recommended):**

```bash
python run.py
# or: python app.py
```

Serves the dashboard and MJPEG stream at `http://127.0.0.1:5000`.

**Standalone / offline prototype:**

```bash
python carecam.py
```

Opens a native OpenCV window; press `q` to stop. Uses a single model and fires WhatsApp/desktop alerts directly from the capture loop.

---

## Use Cases

- Hospital and elderly-care patient monitoring (fall detection)
- Smart home or facility surveillance
- Campus or workplace safety monitoring
- Behavioral analytics research on top of the activity-classification model

---

## Engineering Notes

Observations worth addressing before production use or a fresh training run:

- **Unused config keys** — `config.json` includes `twilio_sid`, `twilio_auth`, `twilio_from`, and `twilio_to`, but `notifier.py` reads credentials from `.env` via `python-dotenv` instead. These fields are currently dead configuration; consolidate to one source of truth and avoid committing real credentials to `config.json`.
- **Missing dependency pin** — `notifier.py` imports `python-dotenv`, which is not listed in `requirements.txt`.
- **`nc` / class-count mismatch** — `data.yaml` declares `nc: 5` while listing 19 class names (indices `0`–`18`). Verify this is intentional (e.g., two datasets sharing one file) before retraining, since Ultralytics may only respect the first `nc` entries depending on version.
- **Platform-specific camera backend** — `camera_backend: "dshow"` targets Windows. Set it to `"default"` on Linux/macOS, or the engine will fall back automatically but with a startup warning.
- **Hardcoded local paths** — `data.yaml` currently points to an absolute Windows path (`C:/KRISHNA/...`) for the dataset; update this before retraining on another machine.

---

## Authors

| Name |
|---|
| Krishna R |
| Gunaselan S V |
| Meganath C |

If this project is useful to you, a star on the repository helps others discover it.
