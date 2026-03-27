import os
import cv2
import socket

CASCADE_PATH = os.path.join(os.path.dirname(__file__), "haarcascade_frontalface_default.xml")
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

def get_face_cascade():
    cascade_paths = [
        "haarcascade_frontalface_default.xml",
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    ]
    for p in cascade_paths:
        try:
            cc = cv2.CascadeClassifier(p)
            if cc is not None and not cc.empty():
                return cc
        except Exception:
            pass
    return None

_face_cascade = get_face_cascade()

def blur_faces(frame_bgr, ksize=(35, 35)):
    """Blur detected faces with Gaussian blur."""
    if _face_cascade is None:
        return frame_bgr
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
    for (x, y, w, h) in faces:
        ex, ey = max(0, x-5), max(0, y-5)
        ew, eh = min(frame_bgr.shape[1]-ex, w+10), min(frame_bgr.shape[0]-ey, h+10)
        roi = frame_bgr[ey:ey+eh, ex:ex+ew]
        if roi.size == 0:
            continue
        roi_blur = cv2.GaussianBlur(roi, ksize, 0)
        frame_bgr[ey:ey+eh, ex:ex+ew] = roi_blur
    return frame_bgr

def is_internet_available(host="8.8.8.8", port=53, timeout=2):
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except Exception:
        return False
