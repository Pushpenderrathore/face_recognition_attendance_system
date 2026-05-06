# 🎯 Face Recognition Attendance System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green?style=for-the-badge&logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Latest-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-Latest-yellow?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-red?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)

**An AI-powered, real-time face recognition attendance system built with Python and OpenCV.**  
Automates attendance marking using webcam-based facial recognition with the LBPH algorithm.

[Features](#-features) · [Installation](#-installation) · [Usage](#-usage) · [Troubleshooting](#-common-errors--fixes) · [Roadmap](#-future-improvements)

</div>

---

## 📌 Overview

This project replaces manual attendance systems with an intelligent, camera-based solution. It captures face samples from users, trains a lightweight recognition model (LBPH), and automatically marks attendance in real time via webcam — all wrapped in a Tkinter GUI.

> Designed as a final year B.Tech CSE project demonstrating practical applications of computer vision and machine learning.

---

## ✨ Features

| Feature | Description |
|---|---|
| 📸 Face Data Collection | Captures 30 face samples per user via webcam |
| 🧠 LBPH Face Recognition | Trains a Local Binary Pattern Histogram model |
| 🎥 Real-time Detection | Live webcam-based attendance marking |
| 🪪 Custom User IDs | Assign custom IDs during registration |
| 🗂️ Dataset Management | Auto-organizes face images by user |
| 📊 Attendance Logging | Stores attendance records persistently |
| 🖥️ GUI Interface | Tkinter-based graphical attendance dashboard |

---

## 🛠️ Tech Stack

- **Language:** Python 3.11
- **Computer Vision:** OpenCV (`opencv-contrib-python`)
- **Face Recognition Algorithm:** LBPH (Local Binary Pattern Histogram)
- **Numerical Computing:** NumPy
- **Image Processing:** Pillow (PIL)
- **GUI Framework:** Tkinter

---

## 📁 Project Structure

```
face-recognition-attendance-system/
│
├── attendance_system.py      # Main GUI + real-time recognition
├── collect_faces.py          # Face data collection module
├── train_model.py            # Model training module
├── requirements.txt          # Python dependencies
│
├── dataset/                  # Captured face images (auto-generated)
│   └── User.<ID>.<sample>.jpg
│
├── trainer/                  # Trained model files (auto-generated)
│   ├── trainer.yml           # LBPH model weights
│   └── label_map.npy         # User ID → Name mapping
│
├── attendance/               # Attendance records (auto-generated)
└── venv/                     # Python virtual environment (not tracked)
```

---

## 🚀 Installation

### Prerequisites

- macOS (Apple Silicon or Intel)
- [Homebrew](https://brew.sh/) installed
- Python 3.11 with Tkinter support

---

### Step 1 — Clone the Repository

```bash
git clone https://github.com/your-username/face-recognition-attendance-system.git
cd face-recognition-attendance-system
```

---

### Step 2 — Install Python 3.11 with Tkinter (macOS)

> ⚠️ The default macOS Python does **not** include Tkinter. You must install it via Homebrew.

```bash
brew install python@3.11
brew install python-tk@3.11
```

---

### Step 3 — Create a Virtual Environment

```bash
/opt/homebrew/bin/python3.11 -m venv venv
source venv/bin/activate
```

> ✅ Verify activation: your terminal prompt should show `(venv)`

---

### Step 4 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**`requirements.txt`**
```
opencv-contrib-python
numpy
pillow
```

> ⚠️ Do **not** add `cv2` to `requirements.txt` — it's the module name, not the package. Use `opencv-contrib-python` instead.

---

## 📖 Usage

### Step 1 — Collect Face Data

```bash
python collect_faces.py
```

- Enter the user's **name** and a **custom ID** when prompted
- The system captures **30 face samples** via webcam
- Images are saved to `dataset/User.<ID>.<1-30>.jpg`

**Sample output:**
```
User ka naam enter karo: Pushpender
Custom User ID do (Enter chhod do for auto): 5726

[INFO] User ID: 5726
[INFO] 30 samples collect honge
[SAVED] dataset/User.5726.1.jpg
...
[SUCCESS] Pushpender ke 30 samples save ho gaye!
```

---

### Step 2 — Train the Model

```bash
python train_model.py
```

- Reads all images from the `dataset/` folder
- Trains the LBPH face recognizer
- Saves the model and label map to `trainer/`

**Output files:**
```
trainer/trainer.yml      ← LBPH model
trainer/label_map.npy    ← ID → Name mapping
```

---

### Step 3 — Run the Attendance System

```bash
python attendance_system.py
```

- Opens the webcam with a GUI dashboard
- Automatically recognizes registered faces
- Logs attendance with timestamps

---

## 🧠 How LBPH Works

```
Input Frame → Grayscale Conversion → Face Detection (Haar Cascade)
     ↓
LBP Texture Analysis (3×3 pixel neighborhoods)
     ↓
Histogram Generation per region
     ↓
Chi-Square Distance Comparison against trained histograms
     ↓
Identity Prediction + Confidence Score
     ↓
Attendance Marked ✅
```

**Why LBPH?**
- ✅ Works well under varying lighting conditions
- ✅ Computationally lightweight — runs on CPU
- ✅ No GPU or internet required
- ✅ Incremental training support

---

## 🐛 Common Errors & Fixes

### ❌ `error: externally-managed-environment`

This happens when using the system Python instead of a virtual environment.

**Fix:**
```bash
/opt/homebrew/bin/python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

### ❌ `ModuleNotFoundError: No module named '_tkinter'`

Your Python was installed without Tkinter support.

**Fix:**
```bash
brew install python-tk@3.11
```

Then recreate the virtual environment with the correct Python:
```bash
deactivate
rm -rf venv
/opt/homebrew/bin/python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

### ❌ `No matching distribution found for cv2`

`cv2` is a module name, not a PyPI package.

**Fix:** Remove `cv2` from `requirements.txt` and use:
```
opencv-contrib-python
```

---

### ❌ Two separate entries for same user after retraining

If you collect samples multiple times for the same person under different IDs, both entries will appear during training. Use a consistent ID, or clean the `dataset/` folder before re-collecting.

---

## 🔭 Future Improvements

- [ ] 🗄️ Cloud database integration for attendance records
- [ ] 📧 Email/SMS notifications on attendance marking
- [ ] 📱 Mobile app interface (Flutter / React Native)
- [ ] 😷 Face mask detection support
- [ ] 🔒 Anti-spoofing (liveness detection)
- [ ] 📊 Student dashboard with analytics
- [ ] 🌐 Web-based interface (Flask / FastAPI)
- [ ] 👥 Multi-camera support for large classrooms

---

## 👤 Author

**Pushpender Singh Rathore**

- 🎓 B.Tech CSE Student
- 💻 Python Developer
- 🔐 Cybersecurity Enthusiast

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).

---

<div align="center">

Made with ❤️ by Tarun

⭐ Star this repo if you found it useful!

</div>
