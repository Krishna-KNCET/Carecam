<div align="center">

# CareCam AI

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&size=20&pause=1000&color=6E44FF&center=true&vCenter=true&width=520&lines=Real-time+human+activity+monitoring;Powered+by+dual+YOLOv8+models;It+sees+you+fall%2C+so+we+don't+have+to;Now+with+100%25+less+ignoring+alarms)](https://git.io/typing-svg)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Backend-000000?style=flat-square&logo=flask&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-6E44FF?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-ComputerVision-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Coffee](https://img.shields.io/badge/Fueled%20by-Coffee-6F4E37?style=flat-square&logo=buymeacoffee&logoColor=white)
![Visitors](https://komarev.com/ghpvc/?username=Krishna-KNCET&label=Repo%20Views&color=6E44FF&style=flat-square)

</div>

---

## Overview

CareCam AI watches a live camera feed and detects human activity in real time using two YOLOv8 models running together:

- a **safety model**, trained to catch critical events like falling, throwing, and drowsiness
- an **activity model**, trained on a broader set of everyday actions

When a detection crosses a confidence threshold for an abnormal class, the system saves a face-blurred snapshot and sends a WhatsApp alert (via Twilio) and/or a desktop notification. Everything is served through a Flask dashboard with a live video stream.

> In short: it watches, it blurs your face out of respect, and it snitches to your phone the moment something looks off.

---

## Demo

<div align="center">

<!--
  Drop your own screen recording here as demo.gif — a 10–15 second clip of
  the dashboard catching a "fall" is more convincing than any paragraph.
  Quick way to make one: record with ScreenToGif (Windows) or Peek (Linux),
  save it as demo.gif in the repo root, then this line will just work.
-->

![Demo](demo.gif)

*(Add `demo.gif` to the repo root — this line will render it automatically once it exists.)*

</div>

---

## Architecture

```mermaid
flowchart LR
    A["Webcam"] --> B["Frame Skip"]
    B --> C1["Safety Model\nYOLOv8"]
    B --> C2["Activity Model\nYOLOv8"]
    C1 --> D["Merge Detections"]
    C2 --> D
    D --> E{"Abnormal class?"}
    E -->|Yes| F["Alert: Face Blur\n+ Snapshot + Notify"]
    E -->|No| G["Annotated Frame"]
    D --> G
    G --> H["Flask MJPEG Stream"]
    H --> I["Browser Dashboard"]
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Inference | YOLOv8 (Ultralytics), OpenCV |
| Backend | Flask, Python `threading` |
| Alerting | Twilio WhatsApp API, Imgur, `plyer` desktop notifications |
| Frontend | HTML / CSS / JS, MJPEG video streaming |

---

## Project Structure

```
Carecam/
├── app.py            # Flask app + detection engine (main entry point)
├── run.py            # Starts the Flask server
├── carecam.py        # Standalone single-model prototype (OpenCV window)
├── notifier.py        # WhatsApp / desktop notifications
├── utils.py           # Face blurring, connectivity check
├── config.json         # Runtime configuration
├── data.yaml           # YOLO dataset definition
├── requirements.txt
├── models/             # Trained model weights
├── templates/           # Dashboard HTML
└── static/              # Dashboard CSS/JS
```

---

## Getting Started

```bash
git clone https://github.com/Krishna-KNCET/Carecam.git
cd Carecam

python -m venv .venv
.venv\Scripts\activate        # Windows

pip install -r requirements.txt
pip install python-dotenv
```

Create a `.env` file for alert credentials:

```env
IMGUR_CLIENT_ID=your_imgur_client_id
TWILIO_ACCOUNT_SID=your_twilio_sid
TWILIO_AUTH_TOKEN=your_twilio_auth_token
TWILIO_FROM=whatsapp:+14155238886
TWILIO_TO=whatsapp:+1XXXXXXXXXX
```

Make sure the trained model weights referenced in `config.json` (`models/best.pt`, `models/best(3).pt`) exist before starting the app.

**Run the dashboard:**

```bash
python run.py
```

Opens at `http://127.0.0.1:5000`.

**Run the standalone prototype:**

```bash
python carecam.py
```

---

## Detection Classes

`falling` · `running` · `throwing` · `drowsy` · `walking` · `calling` · `clapping` · `cycling` · `dancing` · `drinking` · `eating` · `fighting` · `hugging` · `laughing` · `listening_to_music` · `sitting` · `sleeping` · `texting` · `using_laptop`

By default, only `falling`, `throwing`, and `drowsy` trigger alerts — everything else is detected and displayed but not alerted on.

---

## Use Cases

- Hospital and elderly-care fall detection
- Smart home / facility surveillance
- Campus or workplace safety monitoring

---

## Authors

| Name |
|---|
| Krishna R |
| Gunaselan S V |
| Meganath C |

If this project is useful to you, a star on the repository helps others discover it.

<div align="center">

*Built with YOLOv8, too much coffee, and a mild fear of missing a fall alert.*

</div>
