import cv2
import os
import time
import json
from ultralytics import YOLO
from notifier import send_whatsapp_alert, desktop_notify

# Get the directory of this script to handle paths correctly
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load config
config_path = os.path.join(BASE_DIR, "config.json")
with open(config_path, "r") as f:
    config = json.load(f)

# Load model path from config or default fallback
MODEL_PATH = config.get(
    "activity_model_weights",
    config.get("yolov8_weights", os.path.join("models", "best.pt")),
)
MODEL_PATH = os.path.join(BASE_DIR, MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

CONFIDENCE_THRESHOLD = float(config.get("confidence_threshold", 0.25))
IOU_THRESHOLD = float(config.get("iou_threshold", 0.45))

SAVE_DIR = os.path.join(BASE_DIR, "captured_images")
os.makedirs(SAVE_DIR, exist_ok=True)

# Load YOLO model
print(f"[INFO] Loading YOLO model from {MODEL_PATH} ...")
model = YOLO(MODEL_PATH)
MODEL_CLASSES = set(model.names.values())

# Get model class names
ABNORMAL_CLASSES = set(config.get("activity_alert_classes", []))
if not ABNORMAL_CLASSES:
    ABNORMAL_CLASSES = set(MODEL_CLASSES)

unknown_activity = ABNORMAL_CLASSES - MODEL_CLASSES
if unknown_activity:
    print(f"[WARN] activity_alert_classes not present in model: {sorted(unknown_activity)}")
print(f"[INFO] Action classes: {sorted(ABNORMAL_CLASSES)}")

def handle_detection(frame, alert_type="Abnormal Activity"):
    ts = time.strftime("%Y%m%d_%H%M%S")
    filename = os.path.join(SAVE_DIR, f"event_{ts}.jpg")
    cv2.imwrite(filename, frame)

    print(f"[ALERT] {alert_type} detected! Saved: {filename}")
    desktop_notify(alert_type, f"Snapshot saved: {filename}")

    try:
        send_whatsapp_alert(alert_type, filename)
    except Exception as e:
        print(f"[WARN] WhatsApp alert failed: {e}")

def main():
    cap = cv2.VideoCapture(0)  # Default camera
    if not cap.isOpened():
        print("[ERROR] Cannot open camera")
        return

    print("Starting CareCam AI (Abnormal Activity Detection). Press 'q' to stop.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to grab frame")
                break

            # Run YOLO prediction
            results = model.predict(
                frame,
                conf=CONFIDENCE_THRESHOLD,
                iou=IOU_THRESHOLD,
                verbose=False,
            )

            for r in results:
                if r is None or r.boxes is None:
                    continue

                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    label = model.names[cls_id]
                    conf = float(box.conf[0])

                    # Debug output
                    print(f"Detected: {label} (Conf: {conf:.2f})")

                    if label in ABNORMAL_CLASSES and conf >= CONFIDENCE_THRESHOLD:
                        handle_detection(frame, alert_type=f"⚠ Abnormal: {label}")

            # Show video feed
            cv2.imshow("CareCam AI", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Stopping CareCam AI...")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
