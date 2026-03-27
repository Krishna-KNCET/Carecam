import os
import cv2
import time
import atexit
import json
import threading
from datetime import datetime

from flask import Flask, Response, jsonify, render_template
from ultralytics import YOLO

from utils import blur_faces, is_internet_available

# ---------------- CONFIG ---------------- #

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")


def _load_config(path):
    if not os.path.exists(path):
        return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to read config.json: {e}")
        return {}


def _resolve_path(path_value, fallback):
    rel = path_value or fallback
    return rel if os.path.isabs(rel) else os.path.join(BASE_DIR, rel)


CONFIG = _load_config(CONFIG_PATH)

DEFAULT_SAFETY_MODEL = os.path.join("models", "best.pt")
DEFAULT_ACTIVITY_MODEL = os.path.join("models", "best(3).pt")

SAFETY_MODEL_PATH = _resolve_path(
    CONFIG.get("safety_model_weights", CONFIG.get("yolov8_weights")),
    DEFAULT_SAFETY_MODEL,
)

ACTIVITY_MODEL_PATH = _resolve_path(
    CONFIG.get("activity_model_weights", CONFIG.get("yolov8_weights")),
    DEFAULT_ACTIVITY_MODEL,
)

SAVE_DIR = _resolve_path(CONFIG.get("save_dir"), "captured_images")
os.makedirs(SAVE_DIR, exist_ok=True)

CONFIDENCE_THRESHOLD = float(CONFIG.get("confidence_threshold", 0.4))
DRAW_CONFIDENCE_THRESHOLD = float(
    CONFIG.get("draw_confidence_threshold", CONFIDENCE_THRESHOLD)
)
SAFETY_ALERT_CONFIDENCE_THRESHOLD = float(
    CONFIG.get("safety_alert_confidence_threshold", CONFIDENCE_THRESHOLD)
)
ACTIVITY_ALERT_CONFIDENCE_THRESHOLD = float(
    CONFIG.get("activity_alert_confidence_threshold", CONFIDENCE_THRESHOLD)
)
SAFETY_DRAW_CONFIDENCE_THRESHOLD = float(
    CONFIG.get("safety_draw_confidence_threshold", DRAW_CONFIDENCE_THRESHOLD)
)
ACTIVITY_DRAW_CONFIDENCE_THRESHOLD = float(
    CONFIG.get("activity_draw_confidence_threshold", DRAW_CONFIDENCE_THRESHOLD)
)
IOU_THRESHOLD = float(CONFIG.get("iou_threshold", 0.45))
FRAME_SKIP = max(1, int(CONFIG.get("frame_skip", 2)))
ALERT_COOLDOWN_SECONDS = max(1, int(CONFIG.get("alert_cooldown_seconds", 5)))
CAMERA_INDEX = int(CONFIG.get("camera_index", 0))
CAMERA_BACKEND = str(CONFIG.get("camera_backend", "dshow")).lower()
   
# Only real abnormal (from safety model)
SAFETY_CLASSES = set(CONFIG.get("safety_alert_classes", ["falling", "throwing", "drowsy"]))

# Optional abnormal from activity model
ACTIVITY_ALERT_CLASSES = set(CONFIG.get("activity_alert_classes", []))

app = Flask(__name__)

# ---------------- ENGINE ---------------- #

class DetectionEngine:
    def __init__(self, camera_index=0):
        print("[INFO] Loading models...")

        if not os.path.exists(SAFETY_MODEL_PATH):
            raise RuntimeError(f"Safety model not found: {SAFETY_MODEL_PATH}")

        if not os.path.exists(ACTIVITY_MODEL_PATH):
            raise RuntimeError(f"Activity model not found: {ACTIVITY_MODEL_PATH}")

        self.safety_model = YOLO(SAFETY_MODEL_PATH)
        self.activity_model = YOLO(ACTIVITY_MODEL_PATH)

        self.safety_model_path = os.path.normpath(SAFETY_MODEL_PATH)
        self.activity_model_path = os.path.normpath(ACTIVITY_MODEL_PATH)

        self.safety_model_classes = set(self.safety_model.names.values())
        self.activity_model_classes = set(self.activity_model.names.values())

        self.safety_alert_classes = SAFETY_CLASSES
        self.activity_alert_classes = (
            ACTIVITY_ALERT_CLASSES
            if ACTIVITY_ALERT_CLASSES
            else set(self.activity_model.names.values())
        )

        unknown_safety = self.safety_alert_classes - self.safety_model_classes
        if unknown_safety:
            print(
                "[WARN] Unknown safety_alert_classes not present in safety model:",
                sorted(unknown_safety),
            )

        unknown_activity = self.activity_alert_classes - self.activity_model_classes
        if unknown_activity:
            print(
                "[WARN] Unknown activity_alert_classes not present in activity model:",
                sorted(unknown_activity),
            )

        print(f"[INFO] Safety model: {self.safety_model_path}")
        print(f"[INFO] Activity model: {self.activity_model_path}")
        print(f"[INFO] Safety classes: {sorted(self.safety_model_classes)}")
        print(f"[INFO] Activity classes: {sorted(self.activity_model_classes)}")

        print("[INFO] Models loaded successfully")

        backend_map = {
            "dshow": cv2.CAP_DSHOW,
            "msmf": cv2.CAP_MSMF,
            "default": None,
        }
        backend = backend_map.get(CAMERA_BACKEND, cv2.CAP_DSHOW)

        if backend is None:
            self.cap = cv2.VideoCapture(camera_index)
        else:
            self.cap = cv2.VideoCapture(camera_index, backend)

        # Fallback for systems where the configured backend fails.
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = cv2.VideoCapture(camera_index)

        # Improve camera quality
        self.cap.set(3, 1280)
        self.cap.set(4, 720)

        if not self.cap.isOpened():
            raise RuntimeError("Webcam not accessible")

        self.mode = "combined"

        self.stats = {
            "total_detections": 0,
            "abnormal_events": 0,
            "alerts_sent": 0,
        }

        self.latest_jpeg = None
        self.latest_alert_message = ""
        self.latest_alert_time = ""
        self.latest_alert_id = 0

        self._frame_count = 0
        self._last_alert_time = 0

        self._running = True
        self._lock = threading.Lock()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ---------------- ALERT ---------------- #

    def _send_alert(self, message, path):
        if is_internet_available():
            print(f"[ALERT SENT] {message}")
            self.stats["alerts_sent"] += 1
        else:
            print("[NO INTERNET] Alert queued")

    def _trigger_alert(self, frame, label):
        now = time.time()

        if now - self._last_alert_time < ALERT_COOLDOWN_SECONDS:
            return

        self._last_alert_time = now

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(SAVE_DIR, f"{label}_{timestamp}.jpg")

        frame = blur_faces(frame.copy())
        cv2.imwrite(filename, frame)

        message = f"{label.upper()} detected at {datetime.now().strftime('%H:%M:%S')}"

        print("[ALERT]", message)

        self.stats["abnormal_events"] += 1
        self.latest_alert_id += 1
        self.latest_alert_message = message
        self.latest_alert_time = datetime.now().isoformat()

        self._send_alert(message, filename)

    # ---------------- DETECTION ---------------- #

    def _process_model(self, model, frame, model_type, annotated, draw_threshold, alert_threshold):
        results = model.predict(
            frame,
            conf=draw_threshold,
            iou=IOU_THRESHOLD,
            verbose=False,
        )

        detections = []

        for result in results:
            if result is None or result.boxes is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()

            for box, conf, cls_id_raw in zip(boxes, confidences, classes):
                conf = float(conf)
                if conf < draw_threshold:
                    continue

                cls_id = int(cls_id_raw)
                if isinstance(model.names, dict):
                    label = model.names.get(cls_id, str(cls_id))
                else:
                    label = model.names[cls_id]

                x1, y1, x2, y2 = map(int, box)

                is_abnormal = False
                if (
                    model_type == "safety"
                    and label in self.safety_alert_classes
                    and conf >= alert_threshold
                ):
                    is_abnormal = True
                if (
                    model_type == "activity"
                    and label in self.activity_alert_classes
                    and conf >= alert_threshold
                ):
                    is_abnormal = True

                color = (0, 0, 255) if is_abnormal else (0, 255, 0)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    annotated,
                    f"{label} {conf:.2f}",
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )

                detections.append((label, conf, is_abnormal, model_type))

        return detections

    # ---------------- MAIN LOOP ---------------- #

    def _loop(self):
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            annotated = frame.copy()
            abnormal_detected = False
            abnormal_labels = set()

            detections = []

            self._frame_count += 1
            should_detect = (self._frame_count % FRAME_SKIP == 0)

            if should_detect and self.mode in ["safety", "combined"]:
                detections += self._process_model(
                    self.safety_model,
                    frame,
                    "safety",
                    annotated,
                    SAFETY_DRAW_CONFIDENCE_THRESHOLD,
                    SAFETY_ALERT_CONFIDENCE_THRESHOLD,
                )

            if should_detect and self.mode in ["activity", "combined"]:
                detections += self._process_model(
                    self.activity_model,
                    frame,
                    "activity",
                    annotated,
                    ACTIVITY_DRAW_CONFIDENCE_THRESHOLD,
                    ACTIVITY_ALERT_CONFIDENCE_THRESHOLD,
                )

            self.stats["total_detections"] += len(detections)

            for label, conf, abnormal, model_type in detections:
                if abnormal:
                    abnormal_detected = True
                    abnormal_labels.add(label)

            if abnormal_detected:
                alert_label = ", ".join(sorted(abnormal_labels)) if abnormal_labels else "abnormal"
                self._trigger_alert(frame, alert_label)

            _, buffer = cv2.imencode(".jpg", annotated)
            self.latest_jpeg = buffer.tobytes()

    # ---------------- API ---------------- #

    def get_frame(self):
        return self.latest_jpeg

    def get_stats(self):
        return self.stats

    def get_state(self):
        return {
            "mode": self.mode,
            "latest_alert_message": self.latest_alert_message,
            "latest_alert_time": self.latest_alert_time,
            "latest_alert_id": self.latest_alert_id,
        }

    def get_model_info(self):
        return {
            "safety_model_path": self.safety_model_path,
            "activity_model_path": self.activity_model_path,
            "safety_model_classes": sorted(self.safety_model_classes),
            "activity_model_classes": sorted(self.activity_model_classes),
            "safety_alert_classes": sorted(self.safety_alert_classes),
            "activity_alert_classes": sorted(self.activity_alert_classes),
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "draw_confidence_threshold": DRAW_CONFIDENCE_THRESHOLD,
            "safety_alert_confidence_threshold": SAFETY_ALERT_CONFIDENCE_THRESHOLD,
            "activity_alert_confidence_threshold": ACTIVITY_ALERT_CONFIDENCE_THRESHOLD,
            "safety_draw_confidence_threshold": SAFETY_DRAW_CONFIDENCE_THRESHOLD,
            "activity_draw_confidence_threshold": ACTIVITY_DRAW_CONFIDENCE_THRESHOLD,
            "iou_threshold": IOU_THRESHOLD,
        }

    def set_mode(self, mode):
        if mode not in {"safety", "activity", "combined"}:
            return
        self.mode = mode
        print("[MODE]", mode)

    def stop(self):
        self._running = False
        self.cap.release()


# ---------------- FLASK ---------------- #

engine = DetectionEngine(camera_index=CAMERA_INDEX)


def generate():
    while True:
        frame = engine.get_frame()
        if frame is None:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stats")
def stats():
    return jsonify(engine.get_stats())


@app.route("/state")
def state():
    return jsonify(engine.get_state())


@app.route("/model_info")
def model_info():
    return jsonify(engine.get_model_info())


@app.route("/set_mode/<mode>", methods=["POST"])
def set_mode(mode):
    engine.set_mode(mode)
    return jsonify({"mode": mode})


@atexit.register
def cleanup():
    engine.stop()


if __name__ == "__main__":
    print("🚀 CareCam AI running at http://127.0.0.1:5000")
    app.run(debug=True, threaded=True, use_reloader=False)