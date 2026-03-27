# 🚨 CareCam AI — Real-Time Patient Monitoring (YOLOv8)

CareCam AI is an intelligent surveillance system that detects human activities like **falling, fighting, and abnormal behavior** in real-time using YOLOv8. It sends instant alerts via WhatsApp (Twilio) or desktop notifications.

---

## 🎯 Features

* 🎥 Real-time camera monitoring
* 🧠 YOLOv8-based human detection
* 📦 Bounding box visualization
* 🚨 Fall detection alerts
* 📱 WhatsApp alerts (Twilio integration)
* 💻 Desktop notification fallback
* 🔒 Secure environment variable setup

---

## 🎥 Demo

👉 Add your demo GIF here after recording

```
![Demo](demo.gif)
```

---

## 📸 Screenshots

👉 Add screenshots here

* Dashboard UI
* Live detection with bounding boxes
* Alert notifications

---

## 🧩 System Architecture

* Frontend → HTML, CSS, JavaScript
* Backend → Flask
* AI Model → YOLOv8
* Notifications → Twilio + Desktop

---

## 🚀 Quick Start

### 1. Clone the repository

```
git clone https://github.com/Krishna-KNCET/Carecam.git
cd Carecam
```

### 2. Create virtual environment

```
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

### 4. Run the application

```
python app.py
```

---

## 💡 Use Cases

* 🏥 Hospital patient monitoring
* 👴 Elderly fall detection
* 🏢 Smart surveillance systems
* 🏫 Campus safety monitoring

---

## ⚠️ Notes

* Model weights (.pt) are not included due to size limits
* Use your own trained YOLOv8 model
* Configure `.env` for Twilio and Imgur

---

## 👨‍💻 Author

Krishna R
Computer Science Student

---

## ⭐ Support

If you like this project, give it a ⭐ on GitHub!
